import os

def merge_txt_files(directory_path, output_file_path):
    # Create a new file for the merged content
    with open(output_file_path, 'w', encoding='utf-8') as output_file:
        # Iterate through all files in the directory
        for filename in os.listdir(directory_path):
            if filename.endswith('.txt'):
                file_path = os.path.join(directory_path, filename)
                with open(file_path, 'r', encoding='utf-8') as input_file:
                    # Write the content of each file into the merged file
                    output_file.write(input_file.read())
                    output_file.write('\n')  # Add a new line after each file's content
    print(f"Merged files saved to {output_file_path}")

# Example usage
directory_path = 'D:/PyCharm 2023.3.4/代码/pythonProject/代码/旧daima/提取数据'  # Replace with the path to your folder
output_file_path = 'D:/PyCharm 2023.3.4/代码/pythonProject/代码/旧daima/提取数据/smap.txt'  # Replace with the path to save the merged file

merge_txt_files(directory_path, output_file_path)
