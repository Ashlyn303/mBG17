import os
import math
from fabric import Connection

# Server connection details
#hostname = 'yeti.engr.colostate.edu'
#port = 22  # default SSH port
#username = 'tagteam'
#password = 'frankenbodies'

ssh = create_scp_connection(hostname, port, username, password)


# Configuration
servers = [
    {'host': 'yeti.engr.colostate.edu', 'user': 'tagteam'},
    {'host': 'sleet.engr.colostate.edu', 'user': 'tagteam'},
    {'host': 'frost.engr.colostate.edu', 'user': 'username3'},
    # Add more servers as needed
]
input_file = 'large_sequence_file.fasta'
output_dir = 'mmseq_results'
chunk_size = math.ceil(8000 / len(servers))  # Divide 8000 sequences by number of servers

def split_fasta(input_file, chunk_size):
    chunks = []
    current_chunk = []
    seq_count = 0

    with open(input_file, 'r') as f:
        for line in f:
            if line.startswith('>'):
                if seq_count == chunk_size and current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = []
                    seq_count = 0
                seq_count += 1
            current_chunk.append(line)

    if current_chunk:
        chunks.append(current_chunk)

    return chunks

def process_chunk(connection, chunk, chunk_index):
    chunk_filename = f'chunk_{chunk_index}.fasta'
    remote_input = f'/tmp/{chunk_filename}'
    remote_output = f'/tmp/output_{chunk_index}'

    # Write chunk to a temporary file
    with open(chunk_filename, 'w') as f:
        f.writelines(chunk)

    # Upload the chunk to the server
    connection.put(chunk_filename, remote_input)

    # Run mmseq command
    mmseq_cmd = f'mmseq easy-search {remote_input} /path/to/target_db {remote_output} /path/to/tmp'
    #mmseq_cmd = f'mmseq easy-cluster --min-seq-id 0.62 -c 0.8 --cov-mode 1'
    connection.run(mmseq_cmd)

    # Download results
    connection.get(remote_output, f'{output_dir}/result_{chunk_index}')

    # Clean up
    connection.run(f'rm {remote_input} {remote_output}')
    os.remove(chunk_filename)

def main():
    os.makedirs(output_dir, exist_ok=True)
    chunks = split_fasta(input_file, chunk_size)

    for i, (server, chunk) in enumerate(zip(servers, chunks)):
        with Connection(host=server['host'], user=server['user']) as conn:
            print(f"Processing chunk {i+1} on {server['host']}")
            process_chunk(conn, chunk, i)

    print("All processing complete. Results are in the 'mmseq_results' directory.")

if __name__ == '__main__':
    main()
