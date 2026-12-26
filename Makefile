.PHONY: all build release debug install-clap clean

PROFILE ?= release

all: build

build:
	cargo build --$(PROFILE)

release:
	cargo build --release

debug:
	cargo build

install-clap: build
	./scripts/install_clap.sh --$(PROFILE)

clean:
	cargo clean
