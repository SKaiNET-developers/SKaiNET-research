# Included by the Makefile of a paper: include ../../../../common/paper-kit/paper.mk
# `make` builds main.pdf with the LaTeX of this machine; `make docker` builds it in a container.

MAIN ?= main
TEXLIVE_IMAGE ?= texlive/texlive:latest-small
# The repository root, so that the container sees common/paper-kit too.
ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../..)
HERE := $(patsubst $(ROOT)/%,%,$(CURDIR))

.PHONY: all docker clean

all: $(MAIN).pdf

$(MAIN).pdf: $(wildcard *.tex sections/*.tex generated/*.tex *.bib)
	pdflatex -interaction=nonstopmode -halt-on-error $(MAIN)
	bibtex $(MAIN)
	pdflatex -interaction=nonstopmode -halt-on-error $(MAIN)
	pdflatex -interaction=nonstopmode -halt-on-error $(MAIN)

docker:
	docker run --rm -v "$(ROOT):/work" -w "/work/$(HERE)" $(TEXLIVE_IMAGE) make all

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out $(MAIN).toc $(MAIN).pdf
