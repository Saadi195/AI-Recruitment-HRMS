"""Scratch script: show the block layout of the fictional sample CV without printing its text."""

import pymupdf

with pymupdf.open("datasets/samples/synthetic_cv.pdf") as document:

    for page in document:

        blocks = page.get_text("blocks")

        for block in blocks:

            if block[6] != 0:
                continue

            print("Coordinates:", block[:4])
            print("Characters:", len(block[4]))
            print("Block number:", block[5])
            print("-" * 40)
