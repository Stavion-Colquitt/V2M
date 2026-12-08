py -3.14 -c "import mir_eval, mir_eval.transcription as t; print(mir_eval.__version__ if hasattr(mir_eval,'__version__') else 'na'); print([n for n in dir(t) if not n.startswith('_')])"
