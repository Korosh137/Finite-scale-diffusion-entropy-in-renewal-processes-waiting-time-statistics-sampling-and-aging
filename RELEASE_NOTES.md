# V80

This release contains the final figure-generation code used for the manuscript, with the MATLAB entry point named `DEA_Renewal`. The source saved in the archived full run used the V79 entry-point name.

The repository source was documented by editing standalone comments. In addition, the top-level function name and the filename of the source copied into each results archive were changed to `DEA_Renewal` and `DEA_Renewal.m`, respectively. All other non-comment lines were verified byte for byte against the supplied final MATLAB source. The checksum of the current non-comment lines concatenated in order (with their original CRLF line endings) is:

```text
SHA-256 685cc922e4e95ee021bec6d0efa5488f456b670c7aee148e8580473eafddf8cf
```

The README includes the recorded master seed, the manuscript figure numbering, and guidance for locating the numerical tables. The historical V79 output folder prefix and the original repository license remain unchanged.

The renamed entry point, source comparison and repository archive were checked locally. The full MATLAB simulation was not rerun for this documentation and naming update.
