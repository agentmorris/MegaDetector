"""

wi_platform_utils.py

Utility functions for working with the Wildlife Insights platform, specifically:

* Retrieving images based on .csv downloads
* Pushing results to the ProcessCVResponse() API (requires an API key)

"""

#%% Imports

import os
import json
import requests

import pandas as pd
import numpy as np

from tqdm import tqdm
from collections import defaultdict

from multiprocessing.pool import Pool, ThreadPool
from functools import partial
from copy import deepcopy

from megadetector.utils.path_utils import insert_before_extension
from megadetector.utils.path_utils import make_executable
from megadetector.utils.path_utils import path_join

from megadetector.utils.ct_utils import split_list_into_n_chunks
from megadetector.utils.ct_utils import split_list_into_fixed_size_chunks
from megadetector.utils.ct_utils import invert_dictionary
from megadetector.utils.ct_utils import compare_values_nan_equal
from megadetector.utils.ct_utils import is_empty

from megadetector.utils.wi_taxonomy_utils import is_valid_prediction_string
from megadetector.utils.wi_taxonomy_utils import no_cv_result_prediction_string
from megadetector.utils.wi_taxonomy_utils import blank_prediction_string

from megadetector.data_management.annotation_constants import DEFAULT_DETECTOR_LABEL_MAP

# Only used when pushing results directly to the platform via the API; any detections we want
# to show in the UI should have at least this confidence value.
min_md_output_confidence = 0.25

md_category_id_to_name = DEFAULT_DETECTOR_LABEL_MAP
md_category_name_to_id = invert_dictionary(md_category_id_to_name)

# Fields expected to be present in a valid WI result
wi_result_fields = ['wi_taxon_id','class','order','family','genus','species','common_name']

# Sample payload for validation
sample_update_payload = {

    "predictions": [
        {
          "project_id": "1234",
          "ignore_data_file_checks": True,
          "prediction": "f1856211-cfb7-4a5b-9158-c0f72fd09ee6;;;;;;blank",
          "prediction_score": 0.81218224763870239,
            "classifications": {
                "classes": [
                    "f1856211-cfb7-4a5b-9158-c0f72fd09ee6;;;;;;blank",
                    "b1352069-a39c-4a84-a949-60044271c0c1;aves;;;;;bird",
                    "90d950db-2106-4bd9-a4c1-777604c3eada;mammalia;rodentia;;;;rodent",
                    "f2d233e3-80e3-433d-9687-e29ecc7a467a;mammalia;;;;;mammal",
                    "ac068717-6079-4aec-a5ab-99e8d14da40b;mammalia;rodentia;sciuridae;dremomys;rufigenis;red-cheeked squirrel"
                ],
                "scores": [
                    0.81218224763870239,
                    0.1096673980355263,
                    0.02707692421972752,
                    0.00771023565903306,
                    0.0049269795417785636
                ]
            },
            "detections": [
                {
                    "category": "1",
                    "label": "animal",
                    "conf": 0.181,
                    "bbox": [
                        0.02421,
                        0.35823999999999989,
                        0.051560000000000009,
                        0.070826666666666746
                    ]
                }
            ],
            "model_version": "3.1.2",
            "prediction_source": "manual_update",
            "data_file_id": "2ea1d2b2-7f84-43f9-af1f-8be0e69c7015"
        }
    ]
}

process_cv_response_url = 'https://api.wildlifeinsights.org/api/v1/data-file/process-CV-response'
get_auth_token_url = 'https://api.wildlifeinsights.org/v1/auth/m2m/token'


#%% Functions for managing WI downloads

def read_sequences_from_download_bundle(download_folder):
    """
    Reads all sequences.csv files from [download_folder], returns a dict mapping sequence_id
    values to a list of dicts that describe each image.  It's a list of dicts rather than a
    single dict because sequences may appear more than once, typically indicating multiple
    species.

    Args:
        download_folder (str): a folder containing one or more sequences.csv files, typically
            representing a Wildlife Insights download bundle.  If this is a single .csv
            file, reads just that file.

    Returns:
        dict: Maps string-formatted sequence IDs to dicts with at least the following fields:
            * project_id (int)
            * deployment_id (str)

        May also contain classification fields: wi_taxon_id (str), species, etc.  Returns
        None if no sequence .csv files are available.

    """

    print('Reading sequences from {}'.format(download_folder))

    ##%% Find lists of sequences

    # If the caller supplied a single file
    if os.path.isfile(download_folder):

        sequence_list_files = [download_folder]
        if not (download_folder.startswith('sequence') and download_folder.endswith('.csv')):
            print('Warning: {} does not look like a sequences csv file'.format(download_folder))
            return None

    else:

        assert os.path.isdir(download_folder), \
            'Could not find folder {}'.format(download_folder)

        sequence_list_files = os.listdir(download_folder)
        sequence_list_files = \
            [fn for fn in sequence_list_files if fn.startswith('sequence') and fn.endswith('.csv')]
        sequence_list_files = \
            [path_join(download_folder,fn) for fn in sequence_list_files]
        sequence_list_files = sorted(sequence_list_files)
        print('Found {} sequence list files'.format(len(sequence_list_files)))

    if len(sequence_list_files) == 0:
        return None


    ##%% Read lists of images by deployment

    sequence_id_to_sequence_records = defaultdict(list)

    # i_file = 0; sequence_list_file = sequence_list_files[i_file]
    for i_file,sequence_list_file in enumerate(sequence_list_files):

        print('Reading sequences from list file {} of {} ({})'.format(
            i_file,
            len(sequence_list_files),
            os.path.basename(sequence_list_file)))

        df = pd.read_csv(sequence_list_file,low_memory=False)

        # i_row = 0; row = df.iloc[i_row]
        for i_row,row in tqdm(df.iterrows(),total=len(df)):

            row_dict = row.to_dict()
            sequence_id = row_dict['sequence_id']
            sequence_id_to_sequence_records[sequence_id].append(row_dict)

        # ...for each sequence

    # ...for each list file

    deployment_ids = set()
    for sequence_id in sequence_id_to_sequence_records:

        sequence_records = sequence_id_to_sequence_records[sequence_id]

        for sequence_record in sequence_records:

            deployment_ids.add(sequence_record['deployment_id'])

            # Remove None and NaN
            for k in sequence_record:
                if is_empty(sequence_record[k]):
                    sequence_record[k] = ''

        # ...for each record associated with this sequence ID

    # ...for each sequence ID

    print('Found {} rows in {} deployments'.format(
        len(sequence_id_to_sequence_records),
        len(deployment_ids)))

    return sequence_id_to_sequence_records

# ...def read_sequences_from_download_bundle(...)


def read_images_from_download_bundle(download_folder):
    """
    Reads all images.csv files from [download_folder], returns a dict mapping image IDs
    to a list of dicts that describe each image.  It's a list of dicts rather than a single dict
    because images may appear more than once, typically indicating multiple species.

    Args:
        download_folder (str): a folder containing one or more images.csv files, typically
            representing a Wildlife Insights download bundle.  If this is a single .csv
            file, reads just that file.


    Returns:
        dict: Maps image GUIDs to dicts with at least the following fields:
            * project_id (int)
            * deployment_id (str)
            * image_id (str, should match the key)
            * filename (str, the filename without path at the time of upload)
            * location (str, starting with gs://)

        May also contain classification fields: wi_taxon_id (str), species, etc. Returns
        None if no image .csv files are available.
    """

    print('Reading images from {}'.format(download_folder))

    ##%% Find lists of images

    # If the caller supplied a single file
    if os.path.isfile(download_folder):

        image_list_files = [download_folder]
        if not (download_folder.startswith('images_') and download_folder.endswith('.csv')):
            print('Warning: {} does not look like an images csv file'.format(download_folder))
            return None

    else:

        assert os.path.isdir(download_folder), \
            'Could not find folder {}'.format(download_folder)

        image_list_files = os.listdir(download_folder)
        image_list_files = \
            [fn for fn in image_list_files if fn.startswith('images_') and fn.endswith('.csv')]
        image_list_files = \
            [path_join(download_folder,fn) for fn in image_list_files]
        image_list_files = sorted(image_list_files)
        print('Found {} image list files'.format(len(image_list_files)))

    if len(image_list_files) == 0:
        return None


    ##%% Read lists of images by deployment

    image_id_to_image_records = defaultdict(list)

    # i_file = 0; image_list_file = image_list_files[i_file]
    for i_file,image_list_file in enumerate(image_list_files):

        print('Reading images from list file {} of {} ({})'.format(
            i_file,
            len(image_list_files),
            os.path.basename(image_list_file)))

        df = pd.read_csv(image_list_file,low_memory=False)

        # i_row = 0; row = df.iloc[i_row]
        for i_row,row in tqdm(df.iterrows(),total=len(df)):

            row_dict = row.to_dict()

            # Remove None and NaN
            for k in row_dict:
                if is_empty(row_dict[k]):
                    row_dict[k] = ''

            image_id = row_dict['image_id']
            image_id_to_image_records[image_id].append(row_dict)

        # ...for each image

    # ...for each list file

    deployment_ids = set()
    for image_id in image_id_to_image_records:
        image_records = image_id_to_image_records[image_id]
        for image_record in image_records:
            deployment_ids.add(image_record['deployment_id'])

    print('Found {} rows in {} deployments'.format(
        len(image_id_to_image_records),
        len(deployment_ids)))

    return image_id_to_image_records

# ...def read_images_from_download_bundle(...)


def read_deployments_from_download_bundle(download_folder):
    """
    Reads all deployments.csv files from [download_folder], returns a dict mapping deployment IDs
    to information about each deployment.  Keys in the dict are [project_id]_[deployment_id], so
    keys are unique across projects (deployment IDs are not necessarily unique).

    Args:
        download_folder (str): a folder containing one or more deployments.csv files, typically
            representing a Wildlife Insights download bundle.  If this is a single .csv
            file, reads just that file.


    Returns:
        dict: Maps deployment slugs to dicts with at least the following fields:
            * project_id (int)
            * deployment_id (str)
            * latitude (float)
            * longitude (float)

    """

    print('Reading deployments from {}'.format(download_folder))

    ##%% Find lists of deployments

    # If the caller supplied a single file
    if os.path.isfile(download_folder):

        deployment_list_files = [download_folder]
        if not (download_folder.startswith('deployments') and download_folder.endswith('.csv')):
            print('Warning: {} does not look like an deployments csv file'.format(download_folder))
            return None

    else:

        assert os.path.isdir(download_folder), \
            'Could not find folder {}'.format(download_folder)

        deployment_list_files = os.listdir(download_folder)
        deployment_list_files = \
            [fn for fn in deployment_list_files if fn.startswith('deployment') and fn.endswith('.csv')]
        deployment_list_files = \
            [path_join(download_folder,fn) for fn in deployment_list_files]
        deployment_list_files = sorted(deployment_list_files)
        print('Found {} deployment list files'.format(len(deployment_list_files)))

    if len(deployment_list_files) == 0:
        return None


    ##%% Read lists of deployments

    deployment_slug_to_deployment_info = {}

    # i_file = 0; deployment_list_file = deployment_list_files[i_file]
    for i_file,deployment_list_file in enumerate(deployment_list_files):

        print('Reading deployments from list file {} of {} ({})'.format(
            i_file,
            len(deployment_list_files),
            os.path.basename(deployment_list_file)))

        df = pd.read_csv(deployment_list_file,low_memory=False)

        # i_row = 0; row = df.iloc[i_row]
        for i_row,row in tqdm(df.iterrows(),total=len(df)):

            row_dict = row.to_dict()

            # Remove None and NaN
            for k in row_dict:
                if is_empty(row_dict[k]):
                    row_dict[k] = ''

            deployment_id = row_dict['deployment_id'].strip()
            project_id = str(row_dict['project_id']).strip()
            deployment_slug = project_id + '_' + deployment_id
            assert deployment_slug not in deployment_slug_to_deployment_info, \
                'Deployment slug {} appears more than once in {}'.format(
                    deployment_slug,download_folder)
            deployment_slug_to_deployment_info[deployment_slug] = row_dict

        # ...for each deployment

    # ...for each list file

    print('Found {} deployments'.format(
        len(deployment_slug_to_deployment_info)))

    return deployment_slug_to_deployment_info

# ...def deployment_slug_to_deployment_info(...)


def find_images_in_identify_tab(download_folder_with_identify,download_folder_excluding_identify):
    """
    Based on extracted download packages with and without the "exclude images in 'identify' tab
    checkbox" checked, figure out which images are in the identify tab.  Returns a list of dicts (one
    per image).

    Args:
        download_folder_with_identify (str): the folder containing the download bundle that
            includes images from the "identify" tab
        download_folder_excluding_identify (str): the folder containing the download bundle that
            excludes images from the "identify" tab

    Returns:
        list of dict: list of image records that are present in the identify tab
    """

    ##%% Read data (~30 seconds)

    image_id_to_image_records_with_identify = \
        read_images_from_download_bundle(download_folder_with_identify)
    image_id_to_image_records_excluding_identify = \
        read_images_from_download_bundle(download_folder_excluding_identify)


    ##%% Find images that have not been identified

    all_image_ids_with_identify = set(image_id_to_image_records_with_identify.keys())
    all_image_ids_excluding_identify = set(image_id_to_image_records_excluding_identify.keys())

    image_ids_in_identify_tab = all_image_ids_with_identify.difference(all_image_ids_excluding_identify)

    expected_images_in_identify_tab = len(all_image_ids_with_identify) - len(all_image_ids_excluding_identify)
    assert len(image_ids_in_identify_tab) == expected_images_in_identify_tab, \
        'Expected {} images in identify tab, found {}'.format(
            expected_images_in_identify_tab, len(image_ids_in_identify_tab))

    print('Found {} images with identify, {} in identify tab, {} excluding'.format(
        len(all_image_ids_with_identify),
        len(image_ids_in_identify_tab),
        len(all_image_ids_excluding_identify)))

    image_records_in_identify_tab = []
    deployment_ids_for_downloaded_images = set()

    for image_id in image_ids_in_identify_tab:
        image_records_this_image = image_id_to_image_records_with_identify[image_id]
        assert len(image_records_this_image) > 0, 'Internal error'
        image_records_in_identify_tab.extend(image_records_this_image)
        for image_record in image_records_this_image:
            deployment_ids_for_downloaded_images.add(image_record['deployment_id'])

    print('Found {} records for {} unique images in {} deployments'.format(
        len(image_records_in_identify_tab),
        len(image_ids_in_identify_tab),
        len(deployment_ids_for_downloaded_images)))

    return image_records_in_identify_tab

# ...def find_images_in_identify_tab(...)


def write_prefix_download_command(image_records,
                                  download_dir_base,
                                  force_download=False,
                                  download_command_file=None):
    """
    Write a .sh script to download all images (using gcloud) from the longest common URL
    prefix in the images represented in [image_records].

    Args:
        image_records (list of dict): list of dicts with at least the field 'location'.
            Can also be a dict whose values are lists of record dicts.
        download_dir_base (str): local destination folder
        force_download (bool, optional): overwrite existing files
        download_command_file (str, optional): path of the .sh script we should write, defaults
            to "download_wi_images_with_prefix.sh" in the destination folder.
    """

    ##%% Input validation

    # If a dict is provided, assume it maps image GUIDs to lists of records, flatten to a list
    if isinstance(image_records,dict):
        all_image_records = []
        for k in image_records:
            records_this_image = image_records[k]
            all_image_records.extend(records_this_image)
        image_records = all_image_records

    assert isinstance(image_records,list), \
        'Illegal image record list format {}'.format(type(image_records))
    assert isinstance(image_records[0],dict), \
        'Illegal image record format {}'.format(type(image_records[0]))

    urls = [r['location'] for r in image_records]

    # "urls" is a list of URLs starting with gs://.  Find the highest-level folder
    # that is common to all URLs in the list.  For example, if the list is:
    #
    # gs://a/b/c
    # gs://a/b/d
    #
    # The result should be:
    #
    # gs://a/b
    common_prefix = os.path.commonprefix(urls)

    # Remove the gs:// prefix if it's still there
    if common_prefix.startswith('gs://'):
        common_prefix = common_prefix[len('gs://'):]

    # Ensure the common prefix ends with a '/' if it's not empty
    if (len(common_prefix) > 0) and (not common_prefix.endswith('/')):
        common_prefix = os.path.dirname(common_prefix) + '/'

    print('Longest common prefix: {}'.format(common_prefix))

    if download_command_file is None:
        download_command_file = \
            path_join(download_dir_base,'download_wi_images_with_prefix.sh')

    os.makedirs(download_dir_base,exist_ok=True)

    with open(download_command_file,'w',newline='\n') as f:
        # The --no-clobber flag prevents overwriting existing files
        # The -r flag is for recursive download
        # The gs:// prefix is added back for the gcloud command
        no_clobber_string = ''
        if not force_download:
            no_clobber_string = '--no-clobber'

        cmd = 'gcloud storage cp -r {} "gs://{}" "{}"'.format(
            no_clobber_string,common_prefix,download_dir_base)
        print('Writing download command:\n{}'.format(cmd))
        f.write(cmd + '\n')

    print('Download script written to {}'.format(download_command_file))
    make_executable(download_command_file,catch_exceptions=True)

# ...def write_prefix_download_command(...)


def url_to_relative_path(url,image_flattening='deployment'):
    """
    Convert a WI gs:// URL to a relative path.

    Args:
        url (str): the URL to convert to a relative path
        image_flattening (str, optional): if 'none', relative paths will be stored
            as the entire URL for each image, other than gs://.  Can be 'guid' (just
            store [GUID].JPG) or 'deployment' (store as [deployment]/[GUID].JPG).

    Returns:
        str: converted path
    """

    assert url.startswith('gs://'), 'Illegal URL {}'.format(url)

    relative_path = None

    if (image_flattening is None) or (image_flattening == 'none'):
        relative_path = url.replace('gs://','')
    elif image_flattening == 'guid':
        relative_path = url.split('/')[-1]
    elif image_flattening == 'deployment':
        tokens = url.split('/')
        found_deployment_id = False
        for i_token,token in enumerate(tokens):
            if token == 'deployment':
                assert i_token < (len(tokens)-1), \
                    'Failed to find deployment string in {}'.format(url)
                relative_path = '/'.join(tokens[i_token:])
                relative_path = relative_path.replace('_thumb','')
                found_deployment_id = True
                break

        # ...for each token

        assert found_deployment_id, \
            'Could not find deployment ID for url {}'.format(url)
    else:
        raise ValueError('Unrecognized image flattening scheme {}'.format(image_flattening))

    return relative_path

# ...def url_to_relative_path(...)


def write_download_commands(image_records,
                            download_dir_base,
                            force_download=False,
                            n_download_workers=25,
                            download_command_file_base=None,
                            image_flattening='deployment',
                            script_extension=None):
    """
    Given a list of dicts with at least the field 'location' (a gs:// URL), prepare a set of "gcloud
    storage" commands to download images, and write those to a series of .sh/.bat scripts, along with
    one .sh/.bat script that runs all the others and blocks.

    gcloud commands will use relative paths.

    Args:
        image_records (list of dict): list of dicts with at least the field 'location'.
            Can also be a dict whose values are lists of record dicts.
        download_dir_base (str): local destination folder
        force_download (bool, optional): include gs commands even if the target file exists
        n_download_workers (int, optional): number of scripts to write (that's our hacky way
            of controlling parallelization)
        download_command_file_base (str, optional): path of the .sh script we should write, defaults
            to "download_wi_images.sh" in the destination folder.  Individual worker scripts will
            have a number added, e.g. download_wi_images_00.sh.
        image_flattening (str, optional): if 'none', relative paths will be preserved
            representing the entire URL for each image.  Can be 'guid' (just download to
            [GUID].JPG) or 'deployment' (download to [deployment]/[GUID].JPG).
        script_extension (str, optional): 'bat' or 'sh', or None to auto-select based on
            OS
    """

    ##%% Input validation

    # If a dict is provided, assume it maps image GUIDs to lists of records, flatten to a list
    if isinstance(image_records,dict):
        all_image_records = []
        for k in image_records:
            records_this_image = image_records[k]
            all_image_records.extend(records_this_image)
        image_records = all_image_records

    assert isinstance(image_records,list), \
        'Illegal image record list format {}'.format(type(image_records))
    assert isinstance(image_records[0],dict), \
        'Illegal image record format {}'.format(type(image_records[0]))

    if script_extension is None:
        if os.name == 'nt':
            script_extension = '.bat'
            command_prefix = 'call '
        else:
            script_extension = '.sh'
            command_prefix = ''
    else:
        script_extension = script_extension.lower()
        if not script_extension.startswith('.'):
            script_extension = '.' + script_extension
        assert script_extension in ('.bat','.sh'), \
            'Unrecognized script extension {}'.format(script_extension)

    ##%% Map URLs to relative paths

    # URLs look like:
    #
    # gs://145625555_2004881_2323_name__main/deployment/2241000/prod/directUpload/5fda0ddd-511e-46ca-95c1-302b3c71f8ea.JPG
    if image_flattening is None:
        image_flattening = 'none'
    image_flattening = image_flattening.lower().strip()

    assert image_flattening in ('none','guid','deployment'), \
        'Illegal image flattening strategy {}'.format(image_flattening)

    # Note to self: there is a function in this module called url_to_relative_path
    url_to_relative_path_dict = {}

    for image_record in image_records:

        url = image_record['location']
        relative_path = url_to_relative_path(url=url,
                                             image_flattening=image_flattening)
        assert relative_path is not None, 'Missing relative path for url {}'.format(url)

        # Make sure mappings are unique
        if url in url_to_relative_path_dict:
            assert url_to_relative_path_dict[url] == relative_path, \
                'URL path mapping error'
        else:
            url_to_relative_path_dict[url] = relative_path

    # ...for each image record


    ##%% Make list of gcloud storage commands

    if download_command_file_base is None:
        download_command_file_base = path_join(download_dir_base,
                                               'download_wi_images' + script_extension)

    commands = []
    skipped_urls = []
    downloaded_urls = set()

    # image_record = image_records[0]
    for image_record in tqdm(image_records):

        url = image_record['location']
        if url in downloaded_urls:
            continue

        assert url.startswith('gs://'), 'Illegal URL {}'.format(url)

        relative_path = url_to_relative_path_dict[url]
        abs_path = path_join(download_dir_base,relative_path)

        # Optionally skip files that already exist
        if (not force_download) and (os.path.isfile(abs_path)):
            skipped_urls.append(url)
            continue

        # command = 'gsutil cp "{}" "./{}"'.format(url,relative_path)
        command = command_prefix
        command += 'gcloud storage cp --no-clobber "{}" "./{}"'.format(url,relative_path)
        commands.append(command)

    print('Generated {} commands for {} image records'.format(
        len(commands),len(image_records)))

    print('Skipped {} URLs'.format(len(skipped_urls)))


    ##%% Write those commands out to n scripts

    commands_by_script = split_list_into_n_chunks(commands,n_download_workers)

    local_download_commands = []

    output_dir = os.path.dirname(download_command_file_base)
    os.makedirs(output_dir,exist_ok=True)

    # Write out the download script for each chunk
    # i_script = 0
    for i_script in range(0,n_download_workers):
        if len(commands_by_script[i_script]) == 0:
            continue
        download_command_file = insert_before_extension(download_command_file_base,str(i_script).zfill(2))
        local_download_commands.append(os.path.basename(download_command_file))
        with open(download_command_file,'w',newline='\n') as f:
            for command in commands_by_script[i_script]:
                f.write(command + '\n')
        make_executable(download_command_file,catch_exceptions=True)

    # Write out the main download script
    with open(download_command_file_base,'w',newline='\n') as f:

        if script_extension == '.sh':

            for local_download_command in local_download_commands:
                f.write('./' + local_download_command + ' &\n')
            f.write('wait\n')
            f.write('echo Finished downloads\n')

        else:

            assert script_extension == '.bat', 'Illegal script extension {}'.format(script_extension)

            # There is not an easy way to invoke the scripts in parallel in pure .bat, so we
            # punt to PowerShell for the execution.

            # for local_download_command in local_download_commands:
            #    f.write('call ' + local_download_command + '\n')

            cmd = 'powershell -NoProfile -Command "@('
            quoted_local_download_commands = ["'" + s + "'" for s in local_download_commands]
            cmd += ','.join(quoted_local_download_commands)
            cmd += ') | ForEach-Object { Start-Process $_ -PassThru -NoNewWindow } | Wait-Process"'

            f.write(cmd + '\n')
            f.write('echo Finished downloads\n')

    # ...with open(...)

    make_executable(download_command_file_base,catch_exceptions=True)

# ...def write_download_commands(...)


#%% Functions related to pushing results to the DB

def get_auth_token(client_secret_info, verbose=False):
    """
    Get a temporary auth token from the WI "token" API.

    Args:
        client_secret_info (str or dict): a dict with keys "clientId" and "clientSecret",
            or the filename of a .json file containing that dict.
        verbose (bool, optional): enable additional debug output

    Returns:
        str: auth token, likely with a 60-minute expiration
    """

    if isinstance(client_secret_info,str):
        assert os.path.isfile(client_secret_info), \
            'Could not find client info file {}'.format(client_secret_info)
        with open(client_secret_info,'r') as f:
            d = json.load(f)
            assert 'clientId' in d and 'clientSecret' in d, \
                'File {} does not appear to be a client secret file'.format(client_secret_info)
            client_id = d['clientId']
            client_secret = d['clientSecret']
    else:
        client_id = client_secret_info['clientId']
        client_secret = client_secret_info['clientSecret']

    headers = { 'Content-Type': 'application/json' }
    payload = { 'clientId':client_id,'clientSecret':client_secret }

    response = requests.post(get_auth_token_url, headers=headers, json=payload)

    # Check the response status code
    if response.status_code in (200,201):
        content = response.json()
        assert isinstance(content,dict) and ('token' in content), \
            'Invalid auth header response'
        token = content['token']
        assert isinstance(token,str) and (len(token) > 0), \
            'Invalid auth token'
        if verbose:
            print('Successfully retrieved auth header with token length {}'.format(len(token)))
        return token
    else:
        if verbose:
            print('Error getting auth token: {} {}'.format(response.status_code,response.text))
        return None

# ...def get_auth_token(...)


def prepare_data_update_auth_headers(auth_token):
    """
    Read the authorization token from a text file and prepare http headers.

    Args:
        auth_token (str): a valid WI API token, likely retrieved via get_auth_token()

    Returns:
        dict: http headers, with fields 'Authorization' and 'Content-Type'
    """

    headers = {
        'Authorization': 'Bearer ' + auth_token,
        'Content-Type': 'application/json'
    }

    return headers

# ...def prepare_data_update_auth_headers(...)


def push_results_for_images(payload,
                            headers,
                            url=process_cv_response_url,
                            verbose=False):
    """
    Push results for one or more images represented in [payload] to the
    process_cv_response API, to write to the WI DB.

    Args:
        payload (dict): payload to upload to the API
        headers (dict): authorization headers, see prepare_data_update_auth_headers
        url (str, optional): API URL
        verbose (bool, optional): enable additional debug output

    Return:
        int: response status code
    """

    to_return = {}
    to_return['status_code'] = None
    to_return['error'] = None
    to_return['data_file_ids'] = None

    if verbose:
        print_headers = deepcopy(headers)
        if ('Authorization' in print_headers) and len(print_headers['Authorization']) >= 10:
            print_headers['Authorization'] = print_headers['Authorization'][0:10] + '...'
        print('Sending header {} to URL {}'.format(
            print_headers,url))

    try:

        data_file_ids = []
        for prediction in payload['predictions']:
            data_file_ids.append(prediction['data_file_id'])
        to_return['data_file_ids'] = data_file_ids

        response = requests.post(url, headers=headers, json=payload)
        to_return['status_code'] = response.status_code

        # Check the response status code
        if response.status_code in (200,201):
            if verbose:
                print('Successfully pushed results for {} images'.format(len(payload['predictions'])))
                print(response.headers)
                print(str(response))
        else:
            print(f'Error: {response.status_code} {response.text}')
    except Exception as e:
        print('Warning, error submitting payload: {}'.format(str(e)))
        to_return['error'] = str(e)

    return to_return


def _data_file_ids_for_payload(payload):
    """
    Extract the list of data file IDs from a payload, returning None if the payload
    is malformed.

    Args:
        payload (dict): a payload suitable for push_results_for_images

    Returns:
        list: list of data file IDs, or None if they could not be extracted
    """

    try:
        return [prediction['data_file_id'] for prediction in payload['predictions']]
    except Exception:
        return None


def _write_push_checkpoint(checkpoint_file, chunk_size, n_payloads, n_chunks_completed, results):
    """
    Write a checkpoint for parallel_push_results_for_images.  Writes to a temporary
    file, then swaps it into place with os.replace(), so a crash during the write
    never leaves a truncated checkpoint file.

    Args:
        checkpoint_file (str): checkpoint .json file to write
        chunk_size (int): chunk size used for this job
        n_payloads (int): total number of payloads in this job
        n_chunks_completed (int): number of chunks represented in [results]
        results (list): list of result dicts (one per payload) for all completed chunks
    """

    checkpoint_data = {
        'chunk_size': chunk_size,
        'n_payloads': n_payloads,
        'n_chunks_completed': n_chunks_completed,
        'results': results
    }

    checkpoint_dir = os.path.dirname(os.path.abspath(checkpoint_file))
    os.makedirs(checkpoint_dir, exist_ok=True)

    tmp_file = checkpoint_file + '.tmp'
    with open(tmp_file, 'w') as f:
        json.dump(checkpoint_data, f, indent=1)
    os.replace(tmp_file, checkpoint_file)

# ...def _write_push_checkpoint(...)


def _load_push_checkpoint(checkpoint_file, payload_chunks, chunk_size, n_payloads):
    """
    Load and validate a checkpoint written by _write_push_checkpoint.  Raises an
    error if the checkpoint doesn't appear to match the current job.

    Args:
        checkpoint_file (str): checkpoint .json file to load
        payload_chunks (list): list of payload chunks for the current job
        chunk_size (int): chunk size for the current job
        n_payloads (int): total number of payloads in the current job

    Returns:
        tuple: (n_chunks_completed, results)
    """

    with open(checkpoint_file, 'r') as f:
        checkpoint_data = json.load(f)

    for k in ('chunk_size', 'n_payloads', 'n_chunks_completed', 'results'):
        assert k in checkpoint_data, \
            'Checkpoint file {} is missing field {}'.format(checkpoint_file, k)

    assert checkpoint_data['chunk_size'] == chunk_size, \
        'Checkpoint file {} was written with chunk size {}, current chunk size is {}'.format(
            checkpoint_file, checkpoint_data['chunk_size'], chunk_size)

    assert checkpoint_data['n_payloads'] == n_payloads, \
        'Checkpoint file {} was written for {} payloads, current job has {} payloads'.format(
            checkpoint_file, checkpoint_data['n_payloads'], n_payloads)

    n_chunks_completed = checkpoint_data['n_chunks_completed']
    results = checkpoint_data['results']

    assert n_chunks_completed <= len(payload_chunks), \
        'Checkpoint file {} has {} completed chunks, but the current job has only {} chunks'.format(
            checkpoint_file, n_chunks_completed, len(payload_chunks))

    expected_n_results = sum(len(c) for c in payload_chunks[0:n_chunks_completed])
    assert len(results) == expected_n_results, \
        'Checkpoint file {} has {} results, expected {} for {} completed chunks'.format(
            checkpoint_file, len(results), expected_n_results, n_chunks_completed)

    # Make sure the data file IDs in the checkpoint match the payloads in the
    # completed chunks
    completed_payloads = [p for c in payload_chunks[0:n_chunks_completed] for p in c]
    for i_payload, (payload, result) in enumerate(zip(completed_payloads, results)):
        stored_ids = result.get('data_file_ids', None)
        current_ids = _data_file_ids_for_payload(payload)
        assert stored_ids == current_ids, \
            'Checkpoint file {} does not match payload {}: data file IDs differ'.format(
                checkpoint_file, i_payload)

    print('Resuming from checkpoint {}: {} of {} chunks ({} of {} payloads) already pushed'.format(
        checkpoint_file, n_chunks_completed, len(payload_chunks), len(results), n_payloads))

    return n_chunks_completed, results

# ...def _load_push_checkpoint(...)


def parallel_push_results_for_images(payloads,
                                     auth_info,
                                     url=process_cv_response_url,
                                     verbose=False,
                                     pool_type='thread',
                                     n_workers=10,
                                     chunk_size=None,
                                     checkpoint_file=None):
    """
    Push results for the list of payloads in [payloads] to the process_cv_response API,
    parallelized over multiple workers.

    Args:
        payloads (list of dict): payloads to upload to the API
        auth_info (str or dict): authentication information.  Can be
            a dict with keys "clientId" and "clientSecret", a filename pointing
            to a json file containing that dict, or an already-created auth token
            (string).  An already-created token is not legal if [chunk_size] is not
            None.
        url (str, optional): API URL
        verbose (bool, optional): enable additional debug output
        pool_type (str, optional): 'thread' or 'process'
        n_workers (int, optional): number of parallel workers
        chunk_size (int, optional): if not None, process payloads in chunks of this
            size, retrieving a new auth token before each chunk.  Auth tokens
            typically expire after 60 minutes, so this is useful for jobs that are
            expected to run longer than that.  Requires that [auth_info] be client
            secret information (a dict or a filename), rather than an already-created
            token.
        checkpoint_file (str, optional): if not None, a .json file used to record
            results after each chunk is pushed.  If this file already exists, the job
            resumes from that checkpoint, skipping chunks that were already pushed
            (results for those chunks are returned from the checkpoint).  Results are
            recorded regardless of whether individual calls succeeded.  The file is
            deleted when the job finishes.  Requires that [chunk_size] is not None;
            the chunk size is also the checkpoint interval.

    Returns:
        list of dict: list of results, one per payload, each with fields 'status_code',
        'error', and 'data_file_ids' (see push_results_for_images)
    """

    if checkpoint_file is not None:
        assert chunk_size is not None, \
            'Checkpointing requires a non-None chunk_size (the chunk size is the checkpoint interval)'

    # If we've been given client secret information...
    if isinstance(auth_info,dict) or \
       (isinstance(auth_info,str) and os.path.isfile(auth_info)):

        client_secret_info = auth_info

    # Otherwise we should have been given a valid authentication token...
    else:

        assert isinstance(auth_info,str), 'Invalid authentication information'
        assert chunk_size is None, \
            'chunk_size requires client secret information; new tokens cannot be ' + \
            'created from an existing token'
        client_secret_info = None

    if chunk_size is None:
        payload_chunks = [payloads]
    else:
        print('Breaking {} payloads into chunks of size {}'.format(
            len(payloads),chunk_size))
        assert isinstance(chunk_size,int) and (chunk_size > 0), \
            'Illegal chunk size {}'.format(chunk_size)
        payload_chunks = split_list_into_fixed_size_chunks(payloads,chunk_size)

    def _headers_for_next_chunk():
        """
        Prepare auth headers for the next chunk, retrieving a new token if we have
        client secret information.
        """

        print('Fetching auth information for a new payload chunk')

        if client_secret_info is None:
            auth_token = auth_info
        else:
            auth_token = get_auth_token(client_secret_info, verbose=verbose)
            assert auth_token is not None, 'Failed to retrieve auth token'

        return prepare_data_update_auth_headers(auth_token=auth_token)

    # ...def _headers_for_next_chunk()

    results = []
    n_chunks_completed = 0

    if (checkpoint_file is not None) and os.path.isfile(checkpoint_file):
        n_chunks_completed, results = _load_push_checkpoint(checkpoint_file,
                                                            payload_chunks,
                                                            chunk_size,
                                                            len(payloads))
    elif checkpoint_file is not None:
        print('Checkpoints will be written to {}'.format(checkpoint_file))

    def _chunk_finished(i_chunk):
        """
        Record that chunk [i_chunk] has finished, writing a checkpoint if
        checkpointing is enabled.  Assumes [results] contains results for all
        chunks up to and including [i_chunk].
        """

        if checkpoint_file is not None:
            print('Writing checkpoint file to {}'.format(checkpoint_file))
            _write_push_checkpoint(checkpoint_file,
                                   chunk_size,
                                   len(payloads),
                                   i_chunk + 1,
                                   results)

    # ...def _chunk_finished(...)

    chunks_to_process = list(enumerate(payload_chunks))[n_chunks_completed:]

    if len(chunks_to_process) == 0:

        print('All chunks have already been pushed, nothing to do')

    elif n_workers == 1:

        for i_chunk, payload_chunk in chunks_to_process:

            headers = _headers_for_next_chunk()

            for payload in payload_chunk:
                results.append(push_results_for_images(payload,
                                                       headers=headers,
                                                       url=url,
                                                       verbose=verbose))

            _chunk_finished(i_chunk)

        # ...for each chunk

    else:

        pool = None

        assert pool_type in ('thread','process'), 'Illegal pool type {}'.format(pool_type)

        try:
            if pool_type == 'thread':
                pool_string = 'thread'
                pool = ThreadPool(n_workers)
            else:
                pool_string = 'process'
                pool = Pool(n_workers)

            print('Created a {} pool of {} workers'.format(
                pool_string,n_workers))

            with tqdm(total=len(payloads),initial=len(results)) as progress_bar:

                for i_chunk, payload_chunk in chunks_to_process:

                    headers = _headers_for_next_chunk()

                    for result in pool.imap(
                        partial(push_results_for_images,headers=headers,url=url,verbose=verbose),
                        payload_chunk):
                        results.append(result)
                        progress_bar.update(1)

                    _chunk_finished(i_chunk)

                # ...for each chunk

        finally:

            if pool is not None:
                pool.close()
                pool.join()
                print('Pool closed and joined for WI result uploads')

    assert len(results) == len(payloads), \
        'Mismatch between {} results and {} payloads'.format(
            len(results),len(payloads))

    # The job finished, so we no longer need the checkpoint file
    if (checkpoint_file is not None) and os.path.isfile(checkpoint_file):
        os.remove(checkpoint_file)
        print('Deleted checkpoint file {}'.format(checkpoint_file))

    return results

# ...def parallel_push_results_for_images(...)


def generate_payload_with_replacement_detections(wi_result,
                                                 detections,
                                                 prediction_score=0.9,
                                                 model_version='3.1.2',
                                                 prediction_source='manual_update'):
    """
    Generate a payload for a single image that keeps the classifications from
    [wi_result], but replaces the detections with the MD-formatted list [detections].

    Args:
        wi_result (dict): dict representing a WI prediction result, with at least the
            fields in the constant wi_result_fields
        detections (list): list of WI-formatted detection dicts (with fields ['conf'] and ['category'])
        prediction_score (float, optional): confidence value to use for the combined prediction
        model_version (str, optional): model version string to include in the payload
        prediction_source (str, optional): prediction source string to include in the payload

    Returns:
        dict: dictionary suitable for uploading via push_results_for_images
    """

    payload_detections = []

    # detection = detections[0]
    for detection in detections:
        detection_out = detection.copy()
        detection_out['label'] = md_category_id_to_name[detection['category']]
        if detection_out['conf'] < min_md_output_confidence:
            detection_out['conf'] = min_md_output_confidence
        payload_detections.append(detection_out)

    prediction_string = wi_result_to_prediction_string(wi_result)

    prediction = {}
    prediction['ignore_data_file_checks']  = True
    prediction['prediction'] = prediction_string
    prediction['prediction_score'] = prediction_score

    classifications = {}
    classifications['classes'] = [prediction_string]
    classifications['scores'] = [prediction_score]

    prediction['classifications'] = classifications
    prediction['detections'] = payload_detections
    prediction['model_version'] = model_version
    prediction['prediction_source'] = prediction_source
    prediction['data_file_id'] = wi_result['image_id']
    prediction['project_id'] = str(wi_result['project_id'])
    payload = {}
    payload['predictions'] = [prediction]

    return payload

# ...def generate_payload_with_replacement_detections(...)


def generate_blank_prediction_payload(data_file_id,
                                      project_id,
                                      blank_confidence=0.9,
                                      model_version='3.1.2',
                                      prediction_source='manual_update'):
    """
    Generate a payload that will set a single image to the blank classification, with
    no detections.  Suitable for upload via push_results_for_images.

    Args:
        data_file_id (str): unique identifier for this image used in the WI DB
        project_id (int): WI project ID
        blank_confidence (float, optional): confidence value to associate with this
            prediction
        model_version (str, optional): model version string to include in the payload
        prediction_source (str, optional): prediction source string to include in the payload

    Returns:
        dict: dictionary suitable for uploading via push_results_for_images
    """

    prediction = {}
    prediction['ignore_data_file_checks']  = True
    prediction['prediction'] = blank_prediction_string
    prediction['prediction_score'] = blank_confidence
    prediction['classifications'] = {}
    prediction['classifications']['classes'] = [blank_prediction_string]
    prediction['classifications']['scores'] = [blank_confidence]
    prediction['detections'] = []
    prediction['model_version'] = model_version
    prediction['prediction_source'] = prediction_source
    prediction['data_file_id'] = data_file_id
    prediction['project_id'] = project_id
    payload = {}
    payload['predictions'] = [prediction]

    return payload

# ...def generate_blank_prediction_payload(...)


def generate_no_cv_result_payload(data_file_id,
                                  project_id,
                                  no_cv_confidence=0.9,
                                  model_version='3.1.2',
                                  prediction_source='manual_update'):
    """
    Generate a payload that will set a single image to the blank classification, with
    no detections.  Suitable for uploading via push_results_for_images.

    Args:
        data_file_id (str): unique identifier for this image used in the WI DB
        project_id (int): WI project ID
        no_cv_confidence (float, optional): confidence value to associate with this
            prediction
        model_version (str, optional): model version string to include in the payload
        prediction_source (str, optional): prediction source string to include in the payload

    Returns:
        dict: dictionary suitable for uploading via push_results_for_images
    """

    prediction = {}
    prediction['ignore_data_file_checks']  = True
    prediction['prediction'] = no_cv_result_prediction_string
    prediction['prediction_score'] = no_cv_confidence
    prediction['classifications'] = {}
    prediction['classifications']['classes'] = [no_cv_result_prediction_string]
    prediction['classifications']['scores'] = [no_cv_confidence]
    prediction['detections'] = []
    prediction['model_version'] = model_version
    prediction['prediction_source'] = prediction_source
    prediction['data_file_id'] = data_file_id

    prediction['project_id'] = project_id
    payload = {}
    payload['predictions'] = [prediction]

    return payload

# ...def generate_no_cv_result_payload(...)


def generate_payload_for_prediction_string(data_file_id,
                                           project_id,
                                           prediction_string,
                                           prediction_confidence=0.8,
                                           detections=None,
                                           model_version='3.1.2',
                                           prediction_source='manual_update'):
    """
    Generate a payload that will set a single image to a particular prediction, optionally
    including detections.  Suitable for uploading via push_results_for_images.

    Args:
        data_file_id (str): unique identifier for this image used in the WI DB
        project_id (int): WI project ID
        prediction_string (str): WI-formatted prediction string to include in the payload
        prediction_confidence (float, optional): confidence value to associate with this
            prediction
        detections (list, optional): list of MD-formatted detection dicts, with fields
            ['category'] and 'conf'
        model_version (str, optional): model version string to include in the payload
        prediction_source (str, optional): prediction source string to include in the payload


    Returns:
        dict: dictionary suitable for uploading via push_results_for_images
    """

    assert is_valid_prediction_string(prediction_string), \
        'Invalid prediction string: {}'.format(prediction_string)

    payload_detections = []

    if detections is not None:
        # detection = detections[0]
        for detection in detections:
            detection_out = detection.copy()
            detection_out['label'] = md_category_id_to_name[detection['category']]
            if detection_out['conf'] < min_md_output_confidence:
                detection_out['conf'] = min_md_output_confidence
            payload_detections.append(detection_out)

    prediction = {}
    prediction['ignore_data_file_checks']  = True
    prediction['prediction'] = prediction_string
    prediction['prediction_score'] = prediction_confidence
    prediction['classifications'] = {}
    prediction['classifications']['classes'] = [prediction_string]
    prediction['classifications']['scores'] = [prediction_confidence]
    prediction['detections'] = payload_detections
    prediction['model_version'] = model_version
    prediction['prediction_source'] = prediction_source
    prediction['data_file_id'] = data_file_id
    prediction['project_id'] = project_id

    payload = {}
    payload['predictions'] = [prediction]

    return payload

# ...def generate_payload_for_prediction_string(...)


def validate_payload(payload):
    """
    Verifies that the dict [payload] is compatible with the ProcessCVResponse() API.  Throws an
    error if [payload] is invalid.

    Args:
        payload (dict): payload in the format expected by push_results_for_images.

    Returns:
        bool: successful validation; this is just future-proofing, currently never returns False
    """

    assert isinstance(payload,dict), 'Illegal payload dict'
    assert len(payload.keys()) == 1 and 'predictions' in payload, 'Illegal payload dict'

    # prediction = payload['predictions'][0]
    for prediction in payload['predictions']:

        assert 'project_id' in prediction, \
            'Illegal prediction dict {}'.format(str(prediction))
        if not isinstance(prediction['project_id'],int):
            _ = int(prediction['project_id'])
        assert 'ignore_data_file_checks' in prediction and \
            isinstance(prediction['ignore_data_file_checks'],bool), \
                'Illegal prediction dict {}'.format(str(prediction))
        assert 'prediction' in prediction and \
            isinstance(prediction['prediction'],str) and \
            len(prediction['prediction'].split(';')) == 7, \
                'Illegal prediction dict {}'.format(str(prediction))
        assert 'prediction_score' in prediction and \
            isinstance(prediction['prediction_score'],float), \
                'Illegal prediction dict {}'.format(str(prediction))
        assert 'model_version' in prediction and \
            isinstance(prediction['model_version'],str), \
                'Illegal prediction dict {}'.format(str(prediction))
        assert 'data_file_id' in prediction and \
            isinstance(prediction['data_file_id'],str) and \
            len(prediction['data_file_id']) == 36, \
                'Illegal prediction dict {}'.format(str(prediction))
        assert 'classifications' in prediction and \
            isinstance(prediction['classifications'],dict), \
                'Illegal prediction dict {}'.format(str(prediction))
        classifications = prediction['classifications']
        assert 'classes' in classifications and isinstance(classifications['classes'],list), \
            'Illegal prediction dict {}'.format(str(prediction))
        assert 'scores' in classifications and isinstance(classifications['scores'],list), \
            'Illegal prediction dict {}'.format(str(prediction))
        assert len(classifications['classes']) == len(classifications['scores']), \
            'Illegal prediction dict {}'.format(str(prediction))
        for c in classifications['classes']:
            assert is_valid_prediction_string(c), 'Illegal prediction string {}'.format(c)
        for score in classifications['scores']:
            assert isinstance(score,float) and score >= 0 and score <= 1.0, \
                'Illegal confidence value {}'.format(score)
        assert 'detections' in prediction and isinstance(prediction['detections'],list), \
            'Illegal detections list in {}'.format(str(prediction))

        for detection in prediction['detections']:

            assert isinstance(detection,dict), \
                'Illegal detections dict in prediction {}'.format(str(prediction))
            assert 'category' in detection and detection['category'] in ('1','2','3'), \
                'Illegal detections dict in prediction {}'.format(str(prediction))
            assert 'label' in detection and detection['label'] in ('animal','person','vehicle'), \
                'Illegal detections dict in prediction {}'.format(str(prediction))
            assert 'conf' in detection and \
                isinstance(detection['conf'],float) and \
                detection['conf'] >= 0 and detection['conf'] <= 1.0, \
                    'Illegal detections dict in prediction {}'.format(str(prediction))
            assert 'bbox' in detection and \
                isinstance(detection['bbox'],list) and \
                len(detection['bbox']) == 4, \
                    'Illegal detections dict in prediction {}'.format(str(prediction))

         # ...for each detection

    # ...for each prediction

    return True

# ...def validate_payload(...)


#%% Functions for working with WI results (from the API or from download bundles)

def wi_result_to_prediction_string(r):
    """
    Convert the dict [r] - typically loaded from a row in a downloaded .csv file - to
    a valid prediction string, e.g.:

    1f689929-883d-4dae-958c-3d57ab5b6c16;;;;;;animal
    90d950db-2106-4bd9-a4c1-777604c3eada;mammalia;rodentia;;;;rodent

    Args:
        r (dict): dict containing WI prediction information, with at least the fields
            specified in wi_result_fields.

    Returns:
        str: the result in [r], as a semicolon-delimited prediction string
    """

    values = []
    for field in wi_result_fields:
        if isinstance(r[field],str):
            values.append(r[field].lower())
        else:
            assert isinstance(r[field],float) and np.isnan(r[field]), \
                'Illegal value {} for field {}'.format(str(r[field]), field)
            values.append('')
    s = ';'.join(values)
    assert is_valid_prediction_string(s), 'Invalid prediction string {}'.format(s)
    return s


def record_is_unidentified(record):
    """
    A record is considered "unidentified" if the "identified by" field is either NaN or "computer vision"

    Args:
        record (dict): dict representing a WI result loaded from a .csv file, with at least the
            field "identified_by"

    Returns:
        bool: True if the "identified_by" field is either NaN or a string indicating that this
        record has not yet been human-reviewed.
    """

    identified_by = record['identified_by']
    assert isinstance(identified_by,float) or isinstance(identified_by,str), \
        'Invalid "identified by" string {}'.format(str(identified_by))
    if isinstance(identified_by,float):
        assert np.isnan(identified_by), \
            'Invalid "identified by" string {}'.format(str(identified_by))
        return True
    else:
        return (identified_by.lower() == 'computer vision')


def record_lists_are_identical(records_0,records_1,verbose=False):
    """
    Takes two lists of records in the form returned by read_images_from_download_bundle and
    determines whether they are the same.

    Args:
        records_0 (list of dict): the first list of records to compare
        records_1 (list of dict): the second list of records to compare
        verbose (bool, optional): enable additional debug output

    Returns:
        bool: True if the two lists are identical
    """

    if len(records_0) != len(records_1):
        return False

    # i_record = 0; record_0 = records_0[i_record]
    for i_record,record_0 in enumerate(records_0):
        record_1 = records_1[i_record]
        assert set(record_0.keys()) == set(record_1.keys()), 'Key mismatch'
        for k in record_0.keys():
            if not compare_values_nan_equal(record_0[k],record_1[k]):
                if verbose:
                    print('Image ID: {} ({})\nRecord 0/{}: {}\nRecord 1/{}: {}'.format(
                        record_0['image_id'],record_1['image_id'],
                        k,record_0[k],k,record_1[k]))
                return False

    return True


#%% Validate constants

# This is executed at the time this module gets imported.

blank_payload = generate_blank_prediction_payload('70ede9c6-d056-4dd1-9a0b-3098d8113e0e','1234')
validate_payload(sample_update_payload)
validate_payload(blank_payload)

