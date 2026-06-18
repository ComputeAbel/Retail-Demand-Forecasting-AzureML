from pathlib import Path
import textwrap

def write_mltable_metadata(
    output_dir: Path,
    relative_data_folder: str = "./data/*.parquet",
    schema_url: str = "https://azuremlschemas.azureedge.net/latest/MLTable.schema.json",
    include_path_column: bool = False
) -> None:
    """
    Write an MLTable metadata file to the specified output directory.

    Parameters:
    - output_dir: Path where the MLTable file will be written.
    - relative_data_folder: Relative path or pattern to data files (default: "./data/*.parquet").
    - schema_url: MLTable schema URL (default is latest).
    - include_path_column: Whether to include the source path as a column.
    """
    content = textwrap.dedent(f"""\
        $schema: {schema_url}
        type: mltable
        paths:
          - pattern: {relative_data_folder}
        transformations:
          - read_parquet:
              include_path_column: {str(include_path_column).lower()}
    """)

    mltable_path = output_dir / "MLTable"
    mltable_path.write_text(content.strip())
    print(f"MLTable metadata written to: {mltable_path}")
