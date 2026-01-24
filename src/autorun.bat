@echo off
setlocal enabledelayedexpansion

where python >nul 2>&1
if errorlevel 1 (
  echo Python not found on PATH.
  exit /b 1
)

if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat

if not exist outputs mkdir outputs

call :run "Section 1" python src\section1-normalize\normalize.py || goto :fail
call :run "Section 2" python src\section2-split\split.py || goto :fail
call :run "Section 3" python src\section3-pca\pca.py || goto :fail
call :run "Section 4" python src\section4-data-dataT\visualize.py || goto :fail
call :run "Section 5a" python src\section5-tda\create_raw_splits.py || goto :fail
call :run "Section 5b" python src\section5-tda\tda_complete_analysis.py || goto :fail
call :run "Section 5c" python src\section5-tda\generate_analyses.py || goto :fail
call :run "Section 6" python src\section6-pca-kmeans\cluster.py || goto :fail
call :run "Section 7" python src\section7-pca-ward\ward_cluster.py || goto :fail
call :run "Section 8" python src\section8-pca-gmm\gmm_cluster.py || goto :fail
call :run "Section 9" python src\section9-tda-ward\tda_ward_cluster.py || goto :fail

echo All sections completed.
exit /b 0

:run
set STEP=%~1
echo === %STEP% ===
%2 %3 %4 %5 %6 %7 %8 %9
if errorlevel 1 (
  echo Failed at %STEP%
  exit /b 1
)
echo.
exit /b 0

:fail
echo Pipeline failed.
exit /b 1


