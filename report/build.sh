#!/bin/sh
# builds report/report.pdf from report/report.md (needs pandoc + xelatex)
# Helvetica Neue has the ₸ sign but no arrow, so → is turned into a math arrow first
cd "$(dirname "$0")"
sed 's/→/$\\rightarrow$/g' report.md > .report_build.md
pandoc .report_build.md -o report.pdf --pdf-engine=xelatex -H header.tex \
  -V mainfont="Helvetica Neue" -V monofont="Menlo" -V fontsize=10pt \
  -V geometry:margin=2cm -V colorlinks=true -V linkcolor=blue -V urlcolor=blue \
  --resource-path=. -M title= -M subtitle= -M author= -M date=
rm -f .report_build.md
