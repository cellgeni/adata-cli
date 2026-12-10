"""Preflight sample identity against each converter's output schema."""

from adata.conversion.base import ConversionPlan, Converter, Options


FLAGS = frozenset({"--sample-key", "--index-unique", "--label", "--keep-obs-names"})


def requested(options: Options) -> bool:
    return any(value is not None for value in (
        options.sample_key, options.index_unique, options.label, options.keep_obs_names,
    ))


def check_options(options: Options, dst_format: str) -> None:
    if not requested(options):
        return
    if dst_format not in ("h5ad", "zarr"):
        raise ValueError("Sample identity options require an AnnData output (.h5ad or .zarr).")
    if (options.index_unique is not None or options.label is not None) and options.sample_key is None:
        raise ValueError("--index-unique and --label require --sample-key.")
    if options.sample_key is not None and options.index_unique is None and options.label is None:
        raise ValueError("--sample-key needs --index-unique or --label.")
    for option, value in (("--sample-key", options.sample_key), ("--index-unique", options.index_unique),
                          ("--label", options.label), ("--keep-obs-names", options.keep_obs_names)):
        if value is not None:
            value.encode("utf-8")
            if "\x00" in value:
                raise ValueError(f"{option} cannot contain a NUL character.")


def check_schema(converter: Converter, plan: ConversionPlan, options: Options) -> None:
    names = [(flag, value) for flag, value in (
        ("--keep-obs-names", options.keep_obs_names), ("--label", options.label),
    ) if value is not None]
    schemas = converter.obs_schemas(plan)
    if len(schemas) != len(plan.outputs):
        raise RuntimeError("Converter did not plan an obs schema for every output.")
    for schema in schemas:
        schema.adding(names, portable=plan.dst_format == "zarr")
