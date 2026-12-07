import os
import pandas as pd
from bs4 import BeautifulSoup, NavigableString


def extract_text(entry):
    text_parts = []
    for part in entry.contents:
        if isinstance(part, NavigableString):
            text_parts.append(str(part).strip())
        elif part.name == 'sup':
            text_parts.append('^(' + part.text + ')')
        elif part.name == 'ce:sup':
            text_parts.append('^(' + part.text + ')')
        elif part.name == 'italic':
            text_parts.append('*' + part.text + '*')
        elif part.name == 'ce:italic':
            text_parts.append('*' + part.text + '*')
        elif part.name == 'mml:math':
            text_parts.append(flatten_mathml(part))
        else:
            text_parts.append(part.text)
    return ' '.join(text_parts).replace('\n', ' ').strip()


def flatten_mathml(mathml):
    return ''.join(mathml.strings)


def process_table(table, caption):
    rows = table.find_all('row')
    table_data = [[caption]]
    for row in rows:
        cols = row.find_all('entry')
        row_data = [extract_text(col) for col in cols]
        table_data.append(row_data)
    return table_data


def process_txt_file(txt_path, excel_dir):
    with open(txt_path, 'r', encoding='utf-8') as file:
        xml_content = file.read()

    soup = BeautifulSoup(xml_content, 'xml')

    # Search for all the tables, and be sure to use the correct namespace here.
    tables = soup.find_all('ce:table')

    if not tables:
        print(f"No tables found in {txt_path}")
        return

    # Generate the name of the Excel file (keep the original file name)
    excel_filename = os.path.basename(txt_path).replace('.txt', '.xlsx')
    excel_path = os.path.join(excel_dir, excel_filename)

    # Create Excel writer
    with pd.ExcelWriter(excel_path, engine='xlsxwriter') as writer:
        for i, table in enumerate(tables, start=1):
            # Extract the title of the table
            caption_element = table.find('ce:caption')
            if caption_element:
                simple_para = caption_element.find('ce:simple-para')
                caption_text = simple_para.text if simple_para else f"Table {i}"
            else:
                caption_text = f"Table {i}"

            # Process the table data
            table_data = process_table(table, caption_text)

            # Create a DataFrame and write it to Excel
            df = pd.DataFrame(table_data)

            # Cleaning up worksheet names
            sheet_name = f"Table_{i}"
            if len(caption_text) > 27:
                sheet_name = f"Table_{i}"
            else:
                # Remove illegal characters
                illegal_chars = ['\\', '/', '*', '?', ':', '[', ']']
                clean_name = caption_text
                for char in illegal_chars:
                    clean_name = clean_name.replace(char, '_')
                sheet_name = clean_name[:31]

            df.to_excel(writer, index=False, header=False, sheet_name=sheet_name)

        print(f"Processed {txt_path}: {len(tables)} tables saved to {excel_path}")


# Batch process all the txt files in the directory
def batch_process_txt_files(txt_dir, excel_dir):
    # Create output directory
    os.makedirs(excel_dir, exist_ok=True)

    # The number of files processed through statistics
    processed_count = 0
    error_count = 0

    # Traverse all the txt files in the directory
    for filename in os.listdir(txt_dir):
        if filename.endswith('.txt'):
            try:
                txt_path = os.path.join(txt_dir, filename)
                print(f"\nProcessing: {filename}")
                process_txt_file(txt_path, excel_dir)
                processed_count += 1
            except Exception as e:
                error_count += 1
                print(f"Error processing {filename}: {str(e)}")

    print(f"\n{'=' * 50}")
    print(f"Batch processing completed!")
    print(f"Total files processed: {processed_count}")
    print(f"Files with errors: {error_count}")
    print(f"Excel files saved to: {excel_dir}")


# Usage example
if __name__ == "__main__":
    # Change to your actual path
    txt_dir = r'YOUR_OUTPUT_FOLDER'
    excel_dir = 'YOUR_OUTPUT_FOLDER'

    batch_process_txt_files(txt_dir, excel_dir)