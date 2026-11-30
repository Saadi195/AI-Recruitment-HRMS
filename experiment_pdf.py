import pymupdf

with pymupdf.open("datasets/raw/sample_cv.pdf") as document:

    for page in document:

        blocks = page.get_text("blocks")

        for block in blocks:

            if block[6] != 0:
                continue

            print("Coordinates:", block[:4])
            print("Text:", block[4])
            print("Block number:", block[5])
            print("-" * 40)