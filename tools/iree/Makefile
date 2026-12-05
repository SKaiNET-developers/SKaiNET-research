# Builds the IREE compiler image. versions.env is the single source of the version.
include versions.env
export

REGISTRY ?= skainet

.PHONY: compiler print-versions

compiler:
	docker build \
	  --build-arg IREE_VERSION=$(IREE_VERSION) \
	  --build-arg IREE_PIP_FIND_LINKS=$(IREE_PIP_FIND_LINKS) \
	  -t $(REGISTRY)/iree-compiler:$(IREE_VERSION) \
	  docker/compiler

print-versions:
	@echo IREE_VERSION=$(IREE_VERSION)
