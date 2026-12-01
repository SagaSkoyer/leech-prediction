"""Shared core for the Anki Leech Manager (Saga) add-on.

Imported both by the add-on (as ``leech_rwkv.leechrwkv``) and by the training
scripts (as ``leechrwkv``, via a sys.path entry), which is what keeps the
feature extraction identical between training and serving.

Only :mod:`leechrwkv.column` and :mod:`leechrwkv.predictor` touch Anki; the
rest is plain Python and can be exercised outside it.
"""
