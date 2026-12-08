py -3.14 -c "import sys; print('exe', sys.executable); print('prefix', sys.prefix)"
py -3.14 -c "import mir_eval; print('ok', mir_eval.__file__)"
Set-Location 'C:\Users\stavi\Projects\v2m\v1'
py -3.14 -c "import sys; print('exe2', sys.executable); import mir_eval; print('cwd ok', mir_eval.__file__)"
py -3.14 eval_notes.py --dir runs\v2m_probe\eval
