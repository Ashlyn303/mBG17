import pandas as pd
import xlsxwriter

def filter_cysteine_sequences(input_file, output_csv='LIB2_10-Cys_sequence.csv', output_excel='LIB2_10-Cys_sequence.xlsx'):
    try:
        # Read the CSV file
        df = pd.read_csv(input_file)
        
        # Check if the required column exists
        if 'chain_b_sequence' not in df.columns:
            print("Error: 'chain_b_sequence' column not found in the CSV file")
            return
        
        # Filter rows where chain_b_sequence contains 'C'
        cysteine_df = df[df['chain_b_sequence'].str.contains('C', na=False)]
        
        # Save as CSV
        cysteine_df.to_csv(output_csv, index=False)
        
        # Create a new Excel workbook
        workbook = xlsxwriter.Workbook(output_excel)
        worksheet = workbook.add_worksheet()
        
        # Define formats
        red_format = workbook.add_format({'color': 'red'})
        default_format = workbook.add_format()
        
        # Write headers
        for col, header in enumerate(cysteine_df.columns):
            worksheet.write(0, col, header)
        
        # Find the column index for chain_b_sequence
        sequence_col_idx = list(cysteine_df.columns).index('chain_b_sequence')
        
        # Write data row by row
        for row_idx, row in enumerate(cysteine_df.itertuples(), 1):
            for col_idx, value in enumerate(row[1:]):
                if col_idx == sequence_col_idx:
                    sequence = str(value)
                    # Create a list to store the formatted parts
                    formatted_parts = []
                    
                    # Initialize with empty string if needed
                    if sequence:
                        current_part = ''
                        for char in sequence:
                            if char == 'C':
                                # Add accumulated non-C characters with default format
                                if current_part:
                                    formatted_parts.extend([default_format, current_part])
                                # Add C with red format
                                formatted_parts.extend([red_format, 'C'])
                                current_part = ''
                            else:
                                current_part += char
                        
                        # Add any remaining characters with default format
                        if current_part:
                            formatted_parts.extend([default_format, current_part])
                    
                    # Write the rich text to the cell
                    if formatted_parts:
                        worksheet.write_rich_string(row_idx, col_idx, *formatted_parts)
                    else:
                        worksheet.write(row_idx, col_idx, '')
                else:
                    worksheet.write(row_idx, col_idx, value)
        
        workbook.close()
        
        print(f"Successfully created {output_csv} and {output_excel}")
        print(f"Found {len(cysteine_df)} sequences containing cysteine")
        print("Note: In the Excel file, 'C' characters are colored red")
        
    except FileNotFoundError:
        print("Error: Input file not found")
    except Exception as e:
        print(f"An error occurred: {str(e)}")


# Example usage
if __name__ == "__main__":
    input_file = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure/LIB2_sequence_plddt_results.csv"  # Replace with your input CSV file name
    filter_cysteine_sequences(input_file)