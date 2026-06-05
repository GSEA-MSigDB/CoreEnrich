#!/usr/bin/env python3

"""Simple example: query STRING-db for a small gene list and fetch the interaction network.

Requires the `requests` package.

This module is an example script and is not part of the main analysis flow.
"""

import requests

get_string_version_url = "https://string-db.org/api/tsv/version"

string_api_url = "https://string-db.org/api"
output_format = "json"
method = "network"

# Construct URL
request_url = "/".join([string_api_url, output_format, method])

# Example gene list (modify as needed)
my_genes = ["CDC42", "CDK1", "KIF23", "PLK1", "RAC2", "RACGAP1", "RHOA", "RHOB"]

params = {
    "identifiers": "%0d".join(my_genes),
    "network_flavor": "actions",
}


def _main():
    try:
        # Try fetching and display the STRING API version (best-effort)
        resp = requests.get(get_string_version_url, timeout=10)
        try:
            print("STRING API version:", resp.text.strip())
        except Exception:
            pass
    except Exception:
        pass

    try:
        response = requests.post(request_url, data=params)
        print(response.json())
    except Exception as e:
        print({"error": str(e)})


if __name__ == "__main__":
    _main()
