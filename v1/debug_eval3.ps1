$env:PYTHONNOUSERSITE
$env:PYTHONPATH
py -3.14 -c "import sys,site; print('flags', sys.flags.no_user_site, 'enable', site.ENABLE_USER_SITE)"
& 'C:\Users\stavi\AppData\Local\Python\pythoncore-3.14-64\python.exe' -c "import sys,site; print('direct flags', sys.flags.no_user_site, 'enable', site.ENABLE_USER_SITE)"
& 'C:\Users\stavi\AppData\Local\Python\pythoncore-3.14-64\python.exe' -c "import mir_eval; print('direct ok')"
Get-ChildItem 'C:\Users\stavi\AppData\Roaming\Python\Python314\site-packages' -Filter 'mir_eval*' | Select-Object Name
