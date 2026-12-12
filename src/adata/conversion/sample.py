"""Preflight sample identity against each converter's output schema."""

from typing import Any

from adata.conversion.base import ConversionPlan, Converter, Options


FLAGS = frozenset({"--key", "--index-unique", "--label", "--keep-obs-names"})


def requested(options: Options) -> bool:
    return any(value is not None for value in (
        options.key, options.index_unique, options.label, options.keep_obs_names,
    ))


def check_options(options: Options, dst_format: str) -> None:
    if not requested(options):
        return
    if dst_format not in ("h5ad", "zarr"):
        raise ValueError("Sample identity options require an AnnData output (.h5ad or .zarr).")
    if (options.index_unique is not None or options.label is not None) and options.key is None:
        raise ValueError("--index-unique and --label require --key.")
    if options.key is not None and options.index_unique is None and options.label is None:
        raise ValueError("--key needs --index-unique or --label.")
    for option, value in (("--key", options.key), ("--index-unique", options.index_unique),
                          ("--label", options.label), ("--keep-obs-names", options.keep_obs_names)):
        if value is not None:
            try:
                value.encode("utf-8")
            except UnicodeEncodeError:
                # The shell handed over bytes that are not UTF-8, which
                # Python keeps as surrogates no store can hold.
                raise ValueError(f"{option} is not valid UTF-8 text.") from None
            if "\x00" in value:
                raise ValueError(f"{option} cannot contain a NUL character.")


def require_obs(group: Any, where: str) -> Any:
    """`group["obs"]`, or a refusal naming the source that has none."""
    if "obs" not in group:
        raise ValueError(
            f"{where} has no obs, which --keep-obs-names, --index-unique and "
            "--label change."
        )
    return group["obs"]


def check_schema(converter: Converter, plan: ConversionPlan, options: Options) -> None:
    names = [(flag, value) for flag, value in (
        ("--keep-obs-names", options.keep_obs_names), ("--label", options.label),
    ) if value is not None]
    schemas = converter.obs_schemas(plan)
    if len(schemas) != len(plan.outputs):
        raise RuntimeError("Converter did not plan an obs schema for every output.")
    for schema in schemas:
        schema.adding(names, portable=plan.dst_format == "zarr")
