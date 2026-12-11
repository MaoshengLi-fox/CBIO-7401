"""Library-independent half of the data pipeline: how a unified stay timeline is cut into
samples, tagged, given drug identities, published, locked and sub-sampled.

Every library package (``data_process.mimic`` / ``eicu`` / ``sicdb``) produces the same
timeline events and calls into here; nothing in ``common`` knows a library by name.
"""
