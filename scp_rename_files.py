import os
import paramiko
from scp import SCPClient

def create_scp_connection(hostname, port, username, password):
    """Create an SCP connection to the server."""
    ssh = paramiko.SSHClient()
    ssh.load_system_host_keys()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(hostname, port=port, username=username, password=password)
    return ssh

def scp_and_rename_files(remote_files, local_directory, new_filename):
    with SCPClient(ssh.get_transport()) as scp:
        # Define the local filename based on remote filename and rename rules
        local_path = os.path.join(local_directory, new_filename)
        try:
            # SCP the file
            scp.get(remote_files, local_path=local_path)
            print(f"Successfully downloaded {remote_files} to {local_path}")
        except Exception as e:
            print(f"Failed to copy files from {remote_files}. Error: {e}")

# Server connection details
hostname = 'yeti.engr.colostate.edu'
port = 22  # default SSH port
username = 'tagteam'
password = 'frankenbodies'

ssh = create_scp_connection(hostname, port, username, password)

# Remote directories to iterate over and local path to copy files to
for pd in [20]:
    for k in range(1, 126, 1):
        remote_directory = '/home/tagteam/projects/RFDpipe_calcs/mBG17_peptide_recap'
        #remote_directory += '/out.10_1000designs.ashlyn_scFv_binder.scFv_binder.10_'+str(k)+'/scFv_binder.'+str(k)
        #remote_directory += '/out.scFv_binder.partial_diffusion_'+str(pd)+'_provideSeq_Hotspot.'+str(k)+'/partial_diffusion_'+str(pd)+'_provideSeq_Hotspot.'+str(k)
        remote_directory += '/out.scFv_binder.partial_diffusion_'+str(pd)+'_10aa_provideSeq.'+str(k)+'/partial_diffusion_'+str(pd)+'_provideSeq.'+str(k)
        remote_mpnn_files = [remote_directory+'/mpnn_results.csv']

        local_directory = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17'
        #local_directory += '/ProteinMPNN4_2000designs_10aa_06032024'
        local_directory += '/Partial_diffusion_'+str(pd)+'_10aa_provideSeq_09092024'
        #local_directory += '/Partial_diffusion_'+str(pd)+'_10aa_provideSeq_Hotspot_08252024'
        #local_directory += '/Partial_diffusion_'+str(pd)+'_10aa_provideSeq_Hotspot_08292024'
        local_mpnn_directory = local_directory + '/mpnn_results'
        
        #new_mpnn_filename = 'mpnn_2000designs_10aa_'+str(k)+'.csv'
        new_mpnn_filename = 'mpnn_10aa_pd'+str(pd)+'_'+str(k)+'.csv'
        
        scp_and_rename_files(remote_mpnn_files, local_mpnn_directory, new_mpnn_filename)
        
        for j in [0, 1, 2, 3, 4, 5, 6, 7]:
            remote_files = [remote_directory+'/all_pdb/n'+str(j)+'.pdb']
            local_pdb_directory = local_directory+'/pdbs'
            new_filename = '10_pd'+str(pd)+'_provideSeq_'+str(k)+'_'+str(j)+'.pdb'
            
            # Create SSH connection and copy files
            #ssh = create_scp_connection(hostname, port, username, password)
            scp_and_rename_files(remote_files, local_pdb_directory, new_filename)
        

# Don't forget to close the connection
ssh.close()
