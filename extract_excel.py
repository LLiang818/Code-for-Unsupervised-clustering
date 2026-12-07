from zhipuai import ZhipuAI
from pathlib import Path
import pandas as pd
import jsonlines
import time

# APIKey
client = ZhipuAI(api_key=" ")

# Specify the folder path where the Excel file is located
folder_path = Path(r" YOUR_OUTPUT_FOLDER ")


message_content_template = """Please strictly follow the following format to output only JSON. Do not output python code or return redundant information. There are multiple fields in JSON separated by commas [,]:
                        [{{"file_name": "{file_name}",
                        "Corrosion inhibitor name": "The full name of the substance used to slow down the corrosion rate of materials.If there are multiple corrosion inhibitors mixed, such as corrosion inhibitor A + corrosion inhibitor B,corrosion inhibitor A and corrosion inhibitor B. it will not be extracted. I do not need the mixed corrosion inhibitor data."
                        "HOMO (eV)": "The highest occupied molecular orbital energy, if available.",
                        "LUMO (eV)": "The lowest unoccupied molecular orbital energy, if available.",
                        "E (eV)": "Energy gap between HOMO and LUMO, if available.",
                        "Dipole Moment (Debye)": "The measure of the separation of positive and negative charges within a molecule, if available. It can provide insights into the molecule's polarity and reactivity",
                        "Polarizability": "A measure of how easily the electron cloud of a molecule can be distorted by an external electric field, if available. It is related to the molecule's ability to interact with other molecules or fields",
                        "Corrosion environment": "The type of environment in which the corrosion test is conducted, such as 'HCl', 'NaCl solution', or 'CO₂-saturated brine'.",
                        "Corrosion environment concentration": "The concentration of the environment, such as '1M', '0.1M', or 'saturated'.",
                        "corrosion inhibitor concentration": "Corrosion inhibitor concentration, with units such as mM, ppm,mg·L-1 ,mol or wt.%."
                        "Test method name":"Methods used to test corrosion inhibition efficiency, including weight loss, electrochemical method, Polarization method, hydrogen evolution method, etc."
                        "Test duration":"The time during which the experiment is carried out, that is, the time it takes for the corroded material to corrode. The unit may be hours, minutes, or days."
                        "Ambient temperature":"The outside temperature during the experiment will be returned to the Kelvin temperature uniformly. If it is degrees Celsius, it will be converted to the Kelvin temperature."
                        "Corrosion efficiency": "Corrosion inhibition efficiency."
                        "Cabon steel": "If you have a sheet about the composition of carbon steel, integrate information about each component, such as how much carbon is and how much sulfur is."}}
                        {{"file_name": "{file_name}",
                        "Corrosion inhibitor name": "Corrosion inhibitor name A."
                        "HOMO (eV)": "HOMO A.",
                        "LUMO (eV)": "LUMO A.",
                        "E (eV)": "E A.",
                        "Dipole Moment (Debye)":"Dipole Moment A.",
                        "Polarizability":"Polarizability A.",
                        "Corrosion environment": "Environment A.",
                        "Corrosion environment concentration": "Concentration A.",
                        "corrosion inhibitor concentration": "corrosion inhibitor concentration A."
                        "Test method name":"test method name A."
                        "Test duration":"test duration A."
                        "Ambient temperature":"ambient temperature A."
                        "Corrosion efficiency": "Corrosion efficiency A."
                        "Cabon steel": "C-a.,Fe-b."
                        }}
                        {{"file_name": "{file_name}",
                        "Corrosion inhibitor name": "Corrosion inhibitor name B."
                        "HOMO (eV)": "HOMO B.",
                        "LUMO (eV)": "LUMO B.",
                        "E (eV)": "E B.",
                        "Dipole Moment (Debye)":"Dipole Moment B.",
                        "Polarizability":"Polarizability B.",
                        "Corrosion environment": "Environment B.",
                        "Corrosion environment concentration": "Concentration B.",
                        "corrosion inhibitor concentration": "corrosion inhibitor concentration B."
                        "Test method name":"test method name B."
                        "Test duration":"test duration B."
                        "Ambient temperature":"ambient temperature B."
                        "Corrosion efficiency": "Corrosion efficiency B."
                        "Cabon steel": "C-a.,Fe-b."}}]

                        Original file name: {file_name}

                        As a corrosion expert, analyze all the sheets in the provided tables that detail the corrosion inhibition efficiency of the different inhibitors.      
                        For each table, carefully match the concentration of each inhibitor, indicated in columns typically labeled 'C' (with units such as mM, ppm,mg·L-1 ,mol or wt.%), with the corresponding inhibitory efficiency percentages, typically labeled 'IE%' or 'IEw (%)'(with units such as %).      
                        In addition to the corrosion inhibitor concentration, the name of the test method, test duration (typically labeled h,hours,days), and ambient temperature(typically labeled T,K) must also be extracted in detail.      
                        The corrosion environment and the environmental concentration usually appear in the table headings.      
                        Collect the data on HOMO (eV), LUMO (eV), energy gap (E) in eV, dipole moment (in Debye), and polarizability from the tables, ensuring accurate extraction and alignment with other relevant parameters.      
                        If you have a sheet about the composition of carbon steel, integrate information about each component, such as how much carbon is and how much sulfur is.   
                        Ensure accurate alignment of concentration values from the 'C(mM)' column with efficiency values from the 'IEw (%)' column, and verify that all tables within the article are considered.      
                        Avoid confusing these values with different measurements, such as the corrosion rate indicated by 'Wcorr (mg cm−2 h−1)'.      
                        Take care to keep the units unchanged.      
                        Be careful not to miss data.      
                        Please keep all the units.
                         """

# Traverse all Excel files in the folder
excel_files = list(folder_path.glob('*.xlsx'))

# Create the path for the batch request file
batch_requests_path = Path(r"YOUR_OUTPUT_FOLDER")


with jsonlines.open(batch_requests_path, mode='w') as writer:
    for i, excel_file in enumerate(excel_files):
        file_name = excel_file.name

        xls = pd.ExcelFile(excel_file)
        all_tables = []

        for sheet_name in xls.sheet_names:
            df = xls.parse(sheet_name)
            if not df.empty:
                all_tables.append(f"Sheet: {sheet_name}\n{df.to_string(index=False)}")

        if all_tables:
            content = "\n\n".join(all_tables)
        else:
            continue

        message_content = message_content_template.format(file_name=file_name)

        # Batch API
        request_data = {
            "custom_id": f"request-{i}-{file_name.replace('.', '_')}",
            "method": "POST",
            "url": "/v4/chat/completions",
            "body": {
                "model": "glm-4-flash",
                "messages": [{
                    "role": "user",
                    "content": f"File: {file_name}\n\nPlease analyze the following table...\n\n{content}\n\n{message_content}"
                }],
                "max_tokens": 4095
            }
        }

        writer.write(request_data)

# Upload batch request file
batch_file_upload = client.files.create(file=open(batch_requests_path, "rb"), purpose="batch")
print(f"Uploaded batch file with ID: {batch_file_upload.id}")

# Create batch tasks
batch_task = client.batches.create(
    input_file_id=batch_file_upload.id,
    endpoint="/v4/chat/completions",
    completion_window="24h",
    metadata={
        "description": "Corrosion Inhibitor Data Extraction",
        "total_files": len(excel_files)
    }
)
print(f"Created batch task with ID: {batch_task.id}")

# Poll to check the status of batch tasks
while True:
    batch_status = client.batches.retrieve(batch_task.id)
    print(f"Batch status: {batch_status.status}")

    if batch_status.status == "completed":
        break
    elif batch_status.status in ["failed", "expired", "cancelled"]:
        print(f"Batch task {batch_status.status}!")
        break

    time.sleep(60)

# Download Batch Results
if batch_status.status == "completed":
    output_file_id = batch_status.output_file_id
    output_file = client.files.content(output_file_id)
    # TODO: IMPORTANT - Change this path to your actual output folder before running.
    output_path = Path(r"YOUR_OUTPUT_FOLDER\batch_results.jsonl")
    with open(output_path, "wb") as f:
        f.write(output_file.content)
    print(f"Results saved to: {output_path}")

    # Create file mapping table
    file_mapping = []
    for i, excel_file in enumerate(excel_files):
        file_mapping.append({
            "custom_id": f"request-{i}-{excel_file.name.replace('.', '_')}",
            "file_name": excel_file.name,
            "file_path": str(excel_file)
        })

    # Save the file mapping table
    mapping_file = Path(r"YOUR_OUTPUT_FOLDER\batch_results.jsonl")
    import json

    with open(mapping_file, 'w', encoding='utf-8') as f:
        json.dump(file_mapping, f, ensure_ascii=False, indent=2)
    print(f"File mapping saved to: {mapping_file}")

# Delete the uploaded files
try:
    result = client.files.list(purpose="file-extract")
    for i in result.data:
        client.files.delete(file_id=i.id)

    # Delete the batch request files and result files
    client.files.delete(file_id=batch_file_upload.id)
    if batch_status.status == "completed" and output_file_id:
        client.files.delete(file_id=output_file_id)
    print("Cleaned up temporary files.")
except Exception as e:
    print(f"Error cleaning up files: {e}")

print("Batch processing completed!")