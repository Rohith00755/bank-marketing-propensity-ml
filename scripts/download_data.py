"""Download and verify the UCI Bank Marketing dataset."""

from __future__ import annotations

import json

from bank_propensity.data import download_bank_marketing, load_raw_dataframe, validate_and_prepare_dataset


def main() -> None:
    manifest = download_bank_marketing()
    raw_df = load_raw_dataframe()
    _, audit = validate_and_prepare_dataset(raw_df)
    print(json.dumps({"manifest": manifest, "audit": audit.to_dict()}, indent=2))


if __name__ == "__main__":
    main()
