#!/usr/bin/env python3
"""
Script to copy files that don't contain 'mpnn' in their filename to a new folder.
"""

import os
import shutil
import argparse
from pathlib import Path


def copy_non_mpnn_files(source_dir, dest_dir, dry_run=False):
    """
    Copy all files that don't contain 'mpnn' in their filename from source to destination.
    
    Args:
        source_dir: Path to source directory
        dest_dir: Path to destination directory
        dry_run: If True, only print what would be copied without actually copying
    """
    source_path = Path(source_dir)
    dest_path = Path(dest_dir)
    
    # Check if source directory exists
    if not source_path.exists():
        print(f"Error: Source directory '{source_dir}' does not exist.")
        return
    
    if not source_path.is_dir():
        print(f"Error: '{source_dir}' is not a directory.")
        return
    
    # Create destination directory if it doesn't exist (unless dry run)
    if not dry_run:
        dest_path.mkdir(parents=True, exist_ok=True)
        print(f"Destination directory: {dest_path}")
    else:
        print(f"[DRY RUN] Would create/use destination directory: {dest_path}")
    
    # Count files for summary
    total_files = 0
    copied_files = 0
    skipped_files = 0
    
    # Iterate through all files in source directory
    for file_path in source_path.iterdir():
        if file_path.is_file():
            total_files += 1
            filename = file_path.name
            
            # Check if 'mpnn' is NOT in the filename (case-insensitive)
            if 'mpnn' not in filename.lower():
                dest_file_path = dest_path / filename
                
                if dry_run:
                    print(f"[DRY RUN] Would copy: {filename}")
                else:
                    try:
                        shutil.copy2(file_path, dest_file_path)
                        print(f"Copied: {filename}")
                        copied_files += 1
                    except Exception as e:
                        print(f"Error copying {filename}: {e}")
            else:
                if dry_run:
                    print(f"[DRY RUN] Would skip (contains 'mpnn'): {filename}")
                else:
                    print(f"Skipped (contains 'mpnn'): {filename}")
                skipped_files += 1
    
    # Print summary
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"Total files in source: {total_files}")
    if dry_run:
        print(f"Files that would be copied: {total_files - skipped_files}")
        print(f"Files that would be skipped: {skipped_files}")
    else:
        print(f"Files copied: {copied_files}")
        print(f"Files skipped: {skipped_files}")


def main():
    parser = argparse.ArgumentParser(
        description="Copy files that don't contain 'mpnn' in their filename to a new folder."
    )
    parser.add_argument(
        "source",
        help="Source directory containing files to copy"
    )
    parser.add_argument(
        "destination",
        help="Destination directory where files will be copied"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be copied without actually copying files"
    )
    parser.add_argument(
        "--recursive",
        "-r",
        action="store_true",
        help="Recursively copy from subdirectories (maintaining structure)"
    )
    
    args = parser.parse_args()
    
    if args.recursive:
        copy_non_mpnn_files_recursive(args.source, args.destination, args.dry_run)
    else:
        copy_non_mpnn_files(args.source, args.destination, args.dry_run)


def copy_non_mpnn_files_recursive(source_dir, dest_dir, dry_run=False):
    """
    Recursively copy all files that don't contain 'mpnn' in their filename.
    Maintains directory structure.
    """
    source_path = Path(source_dir)
    dest_path = Path(dest_dir)
    
    # Check if source directory exists
    if not source_path.exists():
        print(f"Error: Source directory '{source_dir}' does not exist.")
        return
    
    if not source_path.is_dir():
        print(f"Error: '{source_dir}' is not a directory.")
        return
    
    # Create destination directory if it doesn't exist (unless dry run)
    if not dry_run:
        dest_path.mkdir(parents=True, exist_ok=True)
        print(f"Destination directory: {dest_path}\n")
    else:
        print(f"[DRY RUN] Would create/use destination directory: {dest_path}\n")
    
    # Count files for summary
    total_files = 0
    copied_files = 0
    skipped_files = 0
    
    # Walk through all subdirectories
    for root, dirs, files in os.walk(source_path):
        # Calculate relative path for maintaining structure
        rel_path = Path(root).relative_to(source_path)
        dest_subdir = dest_path / rel_path
        
        # Create subdirectory in destination if needed
        if files and not dry_run:
            dest_subdir.mkdir(parents=True, exist_ok=True)
        
        # Process files in current directory
        for filename in files:
            total_files += 1
            source_file = Path(root) / filename
            
            # Check if 'mpnn' is NOT in the filename (case-insensitive)
            if 'mpnn' not in filename.lower():
                dest_file = dest_subdir / filename
                
                if dry_run:
                    print(f"[DRY RUN] Would copy: {rel_path / filename}")
                else:
                    try:
                        shutil.copy2(source_file, dest_file)
                        print(f"Copied: {rel_path / filename}")
                        copied_files += 1
                    except Exception as e:
                        print(f"Error copying {rel_path / filename}: {e}")
            else:
                if dry_run:
                    print(f"[DRY RUN] Would skip (contains 'mpnn'): {rel_path / filename}")
                skipped_files += 1
    
    # Print summary
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"Total files found: {total_files}")
    if dry_run:
        print(f"Files that would be copied: {total_files - skipped_files}")
        print(f"Files that would be skipped: {skipped_files}")
    else:
        print(f"Files copied: {copied_files}")
        print(f"Files skipped: {skipped_files}")


if __name__ == "__main__":
    main()