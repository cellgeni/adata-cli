"""Job T's DuckDB key matcher, using the ordinary CSV merge command.

Only the two key sorts and the join are replaced. The CSV scanner, lexical
keys, typing, column writer, validation and staged transaction are shared.
Run one command per process: the temporary command hooks are not thread-safe.
DuckDB and Arrow belong to the probe environment, never the base package.
"""

from __future__ import annotations

import argparse
import shutil
import struct
import sys
import warnings
from contextlib import contextmanager
from dataclasses import dataclass

from adata.core.keys import DuplicateKey, MatchCounts, RowMapping, row_key, row_number
from adata.util import workers
from adata.util.staging import scratch_file

BATCH_BYTES = 1 << 20
RESULT_ROWS = 4096
PAIR = struct.Struct("<QQ")


@dataclass
class KeyTable:
    name: str
    count: int = 0
    size: int = 0


class MappingRecords:
    """Fixed-size row references, reopenable without keeping DuckDB alive."""

    def __init__(self, path, count):
        self.path, self.count = path, count
        self.size = path.stat().st_size
        if self.size != count * PAIR.size:
            raise ValueError("DuckDB returned an incomplete row mapping.")

    @contextmanager
    def read(self):
        def records(handle):
            seen = 0
            while block := handle.read(RESULT_ROWS * PAIR.size):
                if len(block) % PAIR.size:
                    raise ValueError("DuckDB row scratch was truncated.")
                for source, table in PAIR.iter_unpack(block):
                    seen += 1
                    yield row_key(source), row_key(table)
            if seen != self.count:
                raise ValueError("DuckDB row scratch changed while it was read.")

        with self.path.open("rb") as handle:
            yield records(handle)


def key_batches(records, table, schema, *, budget, fan_in):
    import pyarrow as pa

    limit = budget // (fan_in + 2) - 256
    allowance = min(BATCH_BYTES, budget)
    keys, rows, held = [], [], 0

    def batch():
        return pa.RecordBatch.from_arrays(
            [pa.array(keys, type=pa.binary()), pa.array(rows, type=pa.uint64())], schema=schema)

    for key, value in records:
        if not isinstance(key, bytes) or not isinstance(value, bytes):
            raise TypeError("External keys and their payloads must be bytes.")
        if len(key) + len(value) > limit:
            raise ValueError("A key record is above the ordinary sort allowance.")
        row = row_number(value)
        # Include both Python containers and the Arrow copy of each key.
        cost = 256 + 2 * len(key)
        if keys and held + cost > allowance:
            yield batch()
            keys, rows, held = [], [], 0
        if cost > allowance:
            raise ValueError("A key record is above the Arrow batch allowance.")
        keys.append(key)
        rows.append(row)
        held += cost
        table.count += 1
        table.size += 16 + len(key) + len(value)
    if keys:
        yield batch()


class Backend:
    def __init__(self, memory_mib=128, spill_mib=8192):
        if memory_mib < 16 or spill_mib < 1:
            raise ValueError("DuckDB needs at least 16 MiB of memory and 1 MiB of spill allowance.")
        self.memory_mib, self.spill_mib = memory_mib, spill_mib
        self.root = self.connection = None
        self.next_table = 0

    def open(self, beside):
        import duckdb

        self.root = scratch_file(beside)
        self.root.unlink()
        self.root.mkdir()
        self.connection = duckdb.connect(str(self.root / "keys.duckdb"), config={
            "threads": workers.count(), "memory_limit": f"{self.memory_mib}MiB",
            "max_temp_directory_size": f"{self.spill_mib}MiB",
            "temp_directory": str(self.root / "spill"),
            "autoinstall_known_extensions": False, "autoload_known_extensions": False,
            "preserve_insertion_order": False,
        })
        self.connection.execute("SET enable_progress_bar = false")

    def close(self):
        unwinding = sys.exc_info()[0] is not None
        try:
            if self.connection is not None:
                try:
                    self.connection.close()
                except Exception as error:
                    if not unwinding:
                        raise
                    warnings.warn(f"Could not close DuckDB scratch: {error}", stacklevel=2)
        finally:
            self.connection = None
            if self.root is not None:
                try:
                    shutil.rmtree(self.root)
                except OSError as error:
                    warnings.warn(f"Could not remove DuckDB scratch {self.root}: {error}", stacklevel=2)
                self.root = None

    @contextmanager
    def load(self, records, beside, *, budget, fan_in=16):
        """Replace a command-level key sort with a disk-backed SQL table."""
        import pyarrow as pa

        first = self.root is None
        try:
            if first:
                self.open(beside)
            table = KeyTable(f"keys{self.next_table}")
            self.next_table += 1
            schema = pa.schema([("k", pa.binary()), ("r", pa.uint64())])
            self.connection.execute(f"CREATE TABLE {table.name} (k BLOB, r UBIGINT)")
            self.connection.execute("BEGIN TRANSACTION")
            # DuckDB pulls a RecordBatchReader's generator on its SQL thread.
            # Materialise one bounded batch on the caller instead, keeping
            # source HDF5 reads and Python termination handling on that thread.
            # Commit once per table, rather than fsyncing every input batch.
            for batch in key_batches(records, table, schema, budget=budget, fan_in=fan_in):
                self.connection.register("input_records", batch)
                try:
                    self.connection.execute(f"INSERT INTO {table.name} SELECT * FROM input_records")
                finally:
                    self.connection.unregister("input_records")
                del batch
            self.connection.execute("COMMIT")
            yield table
        finally:
            if first:
                self.close()

    @contextmanager
    def mapping(self, left, right, beside, *, source_rows, budget, fan_in=16):
        """Check all table keys, then restore source order before writing."""
        con = self.connection
        duplicate = con.execute(
            f"SELECT k, min(r) FROM {right.name} GROUP BY k HAVING count(*) > 1 ORDER BY k LIMIT 1"
        ).fetchone()
        if duplicate is not None:
            key, first = duplicate
            second = con.execute(f"SELECT r FROM {right.name} WHERE k = ? ORDER BY r LIMIT 1 OFFSET 1",
                                 [key]).fetchone()[0]
            raise DuplicateKey(key, first, second)
        largest = con.execute(f"SELECT max(r) FROM {left.name}").fetchone()[0]
        if source_rows < 0 or (largest is not None and largest >= source_rows):
            raise ValueError("A source key has a row outside the source frame.")
        con.execute(f"CREATE TABLE matches AS SELECT l.r AS source_row, r.r AS table_row "
                    f"FROM {left.name} l JOIN {right.name} r USING (k)")
        matched, used = con.execute("SELECT count(*), count(DISTINCT table_row) FROM matches").fetchone()
        # The map gets scratch of its own: the command closes its key sorts,
        # and with the first of them the database folder, once the mapping
        # exists, while the column writes still read the map.
        path = scratch_file(beside)
        try:
            with path.open("wb") as output:
                with con.sql("SELECT * FROM matches ORDER BY source_row").to_arrow_reader(RESULT_ROWS) as reader:
                    for batch in reader:
                        sources = batch.column(0).to_pylist()
                        tables = batch.column(1).to_pylist()
                        output.write(b"".join(PAIR.pack(a, b) for a, b in zip(sources, tables)))
            # Only the small disk map is needed during column writes. Closing
            # here also includes the database's final writes in command timing.
            con.close()
            self.connection = None
            yield RowMapping(MappingRecords(path, matched), MatchCounts(source_rows, right.count, matched, used))
        finally:
            try:
                path.unlink(missing_ok=True)
            except OSError as error:
                warnings.warn(f"Could not remove DuckDB row map {path}: {error}", stacklevel=2)


@contextmanager
def install_backend(*, memory_mib=128, spill_mib=8192):
    from adata.commands import merge

    backend = Backend(memory_mib, spill_mib)
    previous = merge.sorted_records, merge.left_mapping
    merge.sorted_records, merge.left_mapping = backend.load, backend.mapping
    try:
        yield backend
    finally:
        merge.sorted_records, merge.left_mapping = previous


def main(argv=None):
    from adata.cli import main as adata_main

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-mib", type=int, default=128)
    parser.add_argument("--spill-mib", type=int, default=8192)
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- import dataframe ... --merge ...")
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if command[:2] != ["import", "dataframe"] or "--merge" not in command:
        parser.error("Pass -- import dataframe ... --merge ...; only the left merge is supported.")
    import duckdb

    print(f"DuckDB {duckdb.__version__}; memory limit {args.memory_mib} MiB; "
          f"spill limit {args.spill_mib} MiB", file=sys.stderr)
    with install_backend(memory_mib=args.memory_mib, spill_mib=args.spill_mib):
        adata_main(command)


if __name__ == "__main__":
    main()
