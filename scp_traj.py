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

# Remote directories to iterate over and local path to copy files to
for pd in [1]:
    for k in range(1, 21,1):
        for x in range(100):
            for j in ['pX0', 'Xt-1']:
                remote_files = ['/home/tagteam/projects/RFDpipe_calcs/mBG17_peptide_recap/out.10_aa.scFv_binder.partial_diffusion_'+str(pd)+'_10aa.'+str(k)+'/traj/scFv_binder.partial_diffusion_'+str(pd)+'_10aa_'+str(k)+'_'+str(x)+'_'+str(j)+'_traj.pdb']
                local_directory = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/Partial_diffusion_'+str(pd)+'_10aa_08132024/trajs'
                new_filename = 'pd'+str(pd)+'_10_'+str(k)+'_'+str(x)+'_'+str(j)+'.pdb' 
                # Create SSH connection and copy files
                ssh = create_scp_connection(hostname, port, username, password)
                scp_and_rename_files(remote_files, local_directory, new_filename)

# Don't forget to close the connection
ssh.close()

