.PHONY: all clean

all: main.pdf

main.pdf: main.tex references.bib figures/*.tex
	@if command -v tectonic >/dev/null 2>&1; then \
		tectonic -X compile main.tex; \
	elif command -v latexmk >/dev/null 2>&1; then \
		latexmk -pdf -interaction=nonstopmode main.tex; \
	else \
		pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex; \
	fi

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.pdf main.fls main.fdb_latexmk
