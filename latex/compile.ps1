# LaTeX Compilation Script for AMTEAD Paper
# Run this script to compile main.tex to PDF

# Refresh environment variables to access MiKTeX
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")

Write-Host "Starting LaTeX compilation..." -ForegroundColor Green

# First pdflatex pass
Write-Host "`n[1/4] Running pdflatex (first pass)..." -ForegroundColor Cyan
pdflatex -interaction=nonstopmode main.tex

# Run bibtex for bibliography
Write-Host "`n[2/4] Running bibtex for references..." -ForegroundColor Cyan
bibtex main

# Second pdflatex pass
Write-Host "`n[3/4] Running pdflatex (second pass)..." -ForegroundColor Cyan
pdflatex -interaction=nonstopmode main.tex

# Third pdflatex pass (final)
Write-Host "`n[4/4] Running pdflatex (final pass)..." -ForegroundColor Cyan
pdflatex -interaction=nonstopmode main.tex

Write-Host "`nCompilation complete! PDF generated: main.pdf" -ForegroundColor Green

# Open the PDF
if (Test-Path "main.pdf") {
    $pdfInfo = Get-Item "main.pdf"
    Write-Host "File size: $([math]::Round($pdfInfo.Length/1MB, 2)) MB" -ForegroundColor Yellow
    Write-Host "Last modified: $($pdfInfo.LastWriteTime)" -ForegroundColor Yellow
    
    # Ask to open PDF
    $response = Read-Host "`nWould you like to open the PDF? (Y/N)"
    if ($response -eq "Y" -or $response -eq "y") {
        Start-Process "main.pdf"
    }
} else {
    Write-Host "Warning: main.pdf was not generated. Check main.log for errors." -ForegroundColor Red
}
