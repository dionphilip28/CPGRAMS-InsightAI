import os
from glob import glob

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType

PDF_DIR = "./State Reports"
OUTPUT_DIR = "./Extracted Reports"

os.makedirs(OUTPUT_DIR, exist_ok=True)

pdf_files = glob(os.path.join(PDF_DIR, "*.pdf"))

print(f"Total PDFs found: {len(pdf_files)}")

# Configure Docling
pipeline_options = PdfPipelineOptions()
pipeline_options.do_ocr = False
pipeline_options.do_table_structure = True

converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(
            pipeline_options=pipeline_options
        )
    }
)

successful = []
failed = []

for i, pdf_path in enumerate(pdf_files, start=1):

    filename = os.path.basename(pdf_path)
    output_name = os.path.splitext(filename)[0] + ".md"
    output_path = os.path.join(OUTPUT_DIR, output_name)

    print(f"\n[{i}/{len(pdf_files)}] Processing: {filename}")

    try:
        loader = DoclingLoader(
            file_path=pdf_path,
            export_type=ExportType.MARKDOWN,
            converter=converter
        )

        docs = loader.load()

        if not docs or not docs[0].page_content.strip():
            raise ValueError("No text extracted")

        content = "\n\n".join(
            doc.page_content for doc in docs
        )

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(content)

        successful.append(filename)
        print(f"Successfully extracted: {len(content):,} characters")

    except Exception as e:
        failed.append((filename, str(e)))
        print(f"FAILED: {e}")

print("\n========== EXTRACTION SUMMARY ==========")
print("Total PDFs:", len(pdf_files))
print("Successful:", len(successful))
print("Failed:", len(failed))

if failed:
    print("\nFailed files:")
    for filename, error in failed:
        print(filename, "->", error)