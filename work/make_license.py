"""Compose the repository LICENSE.md: canonical BUSL-1.1 text with our parameters."""
txt = open("/tmp/busl.txt").read()
params = """
Parameters

Licensor:             zavaruev
Licensed Work:        Chatty CV test solution (this repository)
                      The Licensed Work is (c) 2026 zavaruev
Additional Use Grant: Noncommercial use is permitted, including production use
                      for noncommercial purposes. Any commercial use requires a
                      separate paid license from the Licensor until the Change Date.
Change Date:          2030-12-22
Change License:       Apache License, Version 2.0

"""
anchor = '"Business Source License" is a trademark of MariaDB Corporation Ab.\n'
assert anchor in txt
txt = txt.replace(anchor, anchor + params, 1)
open("/w/LICENSE.md", "w").write(txt)
print(txt[:900])
