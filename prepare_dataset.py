
from pathlib import Path
import xml.etree.ElementTree as ET
import pandas as pd

# Dataset folders
XML_DIR = Path("dataset/processed/xml")
IMAGE_DIR = Path("dataset/processed/lines")

records = []

# Read all XML files
for xml_file in XML_DIR.glob("*.xml"):
    try:
        root = ET.parse(xml_file).getroot()

        writer_id = root.attrib.get("writer-id")
        document_id = root.attrib.get("id")

        if not writer_id or not document_id:
            continue

        # Find handwriting images belonging to this document
        image_folder = IMAGE_DIR / document_id[:3] / document_id

        if not image_folder.exists():
            continue

        for image_path in image_folder.glob("*.png"):
            records.append({
                "image_path": str(image_path),
                "writer_id": writer_id,
                "document_id": document_id
            })

    except ET.ParseError:
        print(f"Could not parse: {xml_file}")

# Create DataFrame
df = pd.DataFrame(records)

# Save metadata
output_path = Path("dataset/processed/iam_metadata.csv")
df.to_csv(output_path, index=False)

print("\nDataset preparation completed!")
print("Total image records:", len(df))
print("Unique writers:", df["writer_id"].nunique())
print("Metadata saved to:", output_path)
print("\nSample records:")
print(df.head())
