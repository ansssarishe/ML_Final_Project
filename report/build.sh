#!/bin/sh
# builds report/report.pdf (needs xelatex)
cd "$(dirname "$0")"
xelatex -interaction=nonstopmode report.tex > /dev/null
xelatex -interaction=nonstopmode report.tex | grep -E "^!|Overfull|undefined|Output written"
rm -f report.aux report.log report.out report.toc
