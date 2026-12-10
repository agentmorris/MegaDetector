#%% Header

"""

wi_utils_driver.py

Utility cells to work with the wi_taxonomy_utils module.

"""

#%% Imports and constants

import os
import json

# Should we use the geofence from the released package (True), or the source (False)?
use_model_geofence = True

# model_base = os.path.expanduser('~/models/speciesnet/crop')
model_base = 'g:/temp/rc_20261122/speciesnet_4.1.0_rc_20261202'
speciesnet_code_base = r'c:/git/cameratrapai'

classifier_labels_file = None

if use_model_geofence:
    model_info_file = os.path.join(model_base,'info.json')
    with open(model_info_file,'r') as f:
        model_info = json.load(f)
    geofencing_file = os.path.join(model_base,model_info['geofence'])
    taxonomy_file = os.path.join(model_base,model_info['taxonomy'])
    classifier_labels_file = os.path.join(model_base,model_info['classifier_labels'])
else:
    geofencing_file = os.path.join(speciesnet_code_base,'data/model_package/geofence_release.json')
    taxonomy_file = os.path.join(speciesnet_code_base,'data/model_package/taxonomy_release.txt')

# This is not part of the model package, it comes from:
#
# https://github.com/lukes/ISO-3166-Countries-with-Regional-Codes/blob/master/all/all.csv
#
# wget "https://raw.githubusercontent.com/lukes/ISO-3166-Countries-with-Regional-Codes/refs/heads/master/all/all.csv" -O ~/models/speciesnet/country-codes.csv
country_code_file = os.path.join(model_base,'country-codes.csv')

for fn in [geofencing_file,country_code_file,taxonomy_file,classifier_labels_file]:
    if fn is not None:
        assert os.path.isfile(fn), 'Could not find file {}'.format(fn)

us_state_codes = [
    'AL', 'AK', 'AZ', 'AR', 'CA', 'CO', 'CT', 'DE', 'FL', 'GA',
    'HI', 'ID', 'IL', 'IN', 'IA', 'KS', 'KY', 'LA', 'ME', 'MD',
    'MA', 'MI', 'MN', 'MS', 'MO', 'MT', 'NE', 'NV', 'NH', 'NJ',
    'NM', 'NY', 'NC', 'ND', 'OH', 'OK', 'OR', 'PA', 'RI', 'SC',
    'SD', 'TN', 'TX', 'UT', 'VT', 'VA', 'WA', 'WV', 'WI', 'WY',
    'DC'
]


#%% Initialize taxonomy functions

from megadetector.utils.wi_taxonomy_utils import TaxonomyHandler
from megadetector.utils.wi_taxonomy_utils import taxonomy_info_to_taxonomy_string

taxonomy_handler = TaxonomyHandler(taxonomy_file=taxonomy_file,
                                   geofencing_file=geofencing_file,
                                   country_code_file=country_code_file)


#%% Find all taxa allowed in a region

country = 'AUS'
state = None

with open(taxonomy_file,'r',encoding='utf-8') as f:
    lines = f.readlines()

for line in lines:
    assert len(line.split(';')) == 7
    tokens = line.split(';')
    for token in tokens:
        assert ',' not in token

taxon_strings_seven_token = [s.strip() for s in lines]
taxon_strings_five_token = [';'.join(s.split(';')[1:-1]) for s in taxon_strings_seven_token]

five_token_taxon_to_seven_token_taxon = {}
for i_taxon in range(len(taxon_strings_five_token)):
    five_token_taxon_to_seven_token_taxon[taxon_strings_five_token[i_taxon]] = \
        taxon_strings_seven_token[i_taxon]

allowed_taxa_five_token = []
for taxon_string in taxon_strings_five_token:
    allowed = taxonomy_handler.species_allowed_in_country(taxon_string,
                                                          country=country,
                                                          state=state,
                                                          return_status=False)
    if allowed:
        allowed_taxa_five_token.append(taxon_string)

print('{} of {} taxa are allowed in {}'.format(
    len(allowed_taxa_five_token),
    len(taxon_strings_five_token),
    country))

allowed_seven_token_taxa = []

for taxon_five_token in allowed_taxa_five_token:
    taxon_seven_token = five_token_taxon_to_seven_token_taxon[taxon_five_token]
    allowed_seven_token_taxa.append(taxon_seven_token)


#%% Generate a block list

# taxon_name = 'sciurus vulgaris'
# taxonomy_info = taxonomy_handler.binomial_name_to_taxonomy_info[taxon_name]
common_name = 'diprotodontia'
taxonomy_info = taxonomy_handler.common_name_to_taxonomy_info[common_name]

taxonomy_string_short = taxonomy_info_to_taxonomy_string(taxonomy_info)
assert len(taxonomy_string_short.split(';')) == 5

block_list = 'GBR'

rows = taxonomy_handler.generate_csv_rows_for_species(species_string=taxonomy_string_short,
                                                      allow_countries=None,
                                                      block_countries=block_list,
                                                      allow_states=None,
                                                      block_states=None)

# import clipboard; clipboard.copy('\n'.join(rows))
for s in rows:
    print(s)


#%% Look up taxonomy info for a common name

common_name = 'sika deer'
info = taxonomy_handler.common_name_to_taxonomy_info[common_name]
s = taxonomy_info_to_taxonomy_string(info,include_taxon_id_and_common_name=True)
print(s)


#%% Generate a block-except list

block_except_list = 'ALB,AND,ARM,AUT,AZE,BEL,BGR,BIH,BLR,CHE,CYP,CZE,DEU,DNK,ESP,EST,FIN,FRA,GBR,GEO,GRC,HRV,HUN,IRL,IRN,IRQ,ISL,ISR,ITA,KAZ,LIE,LTU,LUX,LVA,MDA,MKD,MLT,MNE,NLD,NOR,POL,PRT,ROU,RUS,SMR,SRB,SVK,SVN,SWE,TUR,UKR,UZB'
species = 'eurasian badger'
species_string = taxonomy_handler.species_string_to_canonical_species_string(species)
rows = taxonomy_handler.generate_csv_rows_to_block_all_countries_except(species_string,block_except_list)

# import clipboard; clipboard.copy('\n'.join(rows))

for s in rows:
    print(s)


#%% Generate a block-except list

block_except_list = 'AUS'
species = 'potoroidae'
species_string = taxonomy_handler.species_string_to_canonical_species_string(species)
rows = taxonomy_handler.generate_csv_rows_to_block_all_countries_except(species_string,block_except_list)

# import clipboard; clipboard.copy('\n'.join(rows))

for s in rows:
    print(s)


#%% Generate a block-except list for states

block_states_except = ['NJ','DE']

species = 'sika deer'
species_string = taxonomy_handler.species_string_to_canonical_species_string(species)

rows = []

for state_code in us_state_codes:
    if state_code in block_states_except:
        row = species_string + ',allow,USA,' + state_code
    else:
        row = species_string + ',block,USA,' + state_code
    rows.append(row)

# import clipboard; clipboard.copy('\n'.join(rows))


#%% Generate an allow-list

taxon = 'gulo gulo'
# taxon = 'eastern fox squirrel'

allow_countries = ['USA']
allow_states = ['ID','MT']
species_string = taxonomy_handler.species_string_to_canonical_species_string(taxon)
taxonomy_info = taxonomy_handler.taxonomy_string_to_taxonomy_info[species_string]

if False:
    taxonomy_info = taxonomy_handler.binomial_name_to_taxonomy_info[taxon]
    taxonomy_string_short = taxonomy_info_to_taxonomy_string(taxonomy_info)
    assert len(taxonomy_string_short.split(';')) == 5

rows = taxonomy_handler.generate_csv_rows_for_species(species_string=species_string,
                                                      allow_countries=allow_countries,
                                                      block_countries=None,
                                                      allow_states=allow_states,
                                                      block_states=None)

# import clipboard; clipboard.copy('\n'.join(rows))

for s in rows:
    print(s)


#%% Generate a block+allow list

common_name = 'sika deer'
info = taxonomy_handler.common_name_to_taxonomy_info[common_name]
taxon_name = info['binomial_name']
taxonomy_info = taxonomy_handler.binomial_name_to_taxonomy_info[taxon_name]
taxonomy_string_short = taxonomy_info_to_taxonomy_string(taxonomy_info)
assert len(taxonomy_string_short.split(';')) == 5

rows = taxonomy_handler.generate_csv_rows_for_species(species_string=taxonomy_string_short,
                                                     allow_countries=None,
                                                     block_countries=None,
                                                     allow_states=['NJ','DE'],
                                                     block_states=['OH','NY'])

# import clipboard; clipboard.copy('\n'.join(rows))

for s in rows:
    print(s)


#%% Determine whether a species is allowed in a location

taxon = 'gulo gulo'
country = 'USA'
state = 'MT'
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=state,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))


#%% Other locations

taxon = 'mustela altaica'
country = 'USA'
state = 'CA'
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=state,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))

taxon = 'pittidae'
country = 'canada'
state = None
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=None,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))

taxon = 'pittidae'
country = 'india'
state = None
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=None,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))

taxon = 'hippopotamidae'
country = 'canada'
state = None
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=None,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))

taxon = 'hippopotamidae'
country = 'colombia'
state = None
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=None,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))

taxon = 'capreolus capreolus'
country = 'united states of america'
state = None
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=None,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))

taxon = 'capreolus capreolus'
country = 'france'
state = None
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=None,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))

taxon = 'meles meles'
country = 'united states of america'
state = None
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=None,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))

taxon = 'meles meles'
country = 'france'
state = None
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=None,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))

taxon = 'capreolus'
country = 'united states of america'
state = None
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=None,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))

taxon = 'capreolus'
country = 'france'
state = None
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=None,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))

taxon = 'canis lupus dingo'
country = 'guatemala'
state = None
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=None,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))

taxon = 'canis lupus dingo'
country = 'australia'
state = None
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=None,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))

taxon = 'macropodidae'
country = 'united states of america'
state = None
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=None,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))

taxon = 'macropodidae'
country = 'AUS'
state = None
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=None,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))

taxon = 'potoroidae'
country = 'united states of america'
state = None
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=None,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))

taxon = 'potoroidae'
country = 'AUS'
state = None
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=None,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))

taxon = 'sika deer'
country = 'china'
state = None
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=state,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))

taxon = 'sika deer'
country = 'USA'
state = 'OH'
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=state,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))

taxon = 'sciurus vulgaris'
country = 'USA'
state = None
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=state,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))

taxon = 'sciurus vulgaris'
country = 'RUS'
state = None
allowed = taxonomy_handler.species_allowed_in_country(taxon,country,state=state,return_status=False)
taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(taxon)
common_name = taxonomy_info['common_name']
print('{} ({}) in {} ({}): {}'.format(taxon,common_name,country,state,allowed))


#%% Verify uniqueness and common names in the label file

label_file = r"G:\temp\rc_20261122\labels_4.1.0_20261201_normalized.txt"

with open(label_file,'r') as f:
    lines = [s.strip() for s in f.readlines() if len(s.strip()) > 0]

print('Read {} lines from {}'.format(len(lines),label_file))

common_to_line = {}

# s = lines[0]
for s in lines:

    tokens = s.split(';')
    assert len(tokens) == 7
    common = tokens[-1]

    # Make sure all taxa have a common name
    assert len(common) > 0

    # Make sure that if the same common name appears twice, the entries
    # are identical
    if common in common_to_line:
        assert common_to_line[common] == s
    else:
        common_to_line[common] = s


#%% Geofence updates

import os

repo_root = os.path.expanduser('~/git/cameratrapai')
geofence_base_files = [os.path.join(repo_root,'data/geofence_base.json'),os.path.join(repo_root,'data/geofence_base_additions_20261202.json')]
geofence_fixes_file = os.path.join(repo_root,'data/geofence_fixes.csv')

model_version = '4.1'

assert model_version in ('4.0','4.1')

if model_version == '4.0':

    model_category_list_file = os.path.join(repo_root,'data/model_package/always_crop_99710272_22x8_v12_epoch_00148.labels.txt')
    taxonomy_file = os.path.join(repo_root,'data/model_package/taxonomy_release.txt')
    geofence_output_file = os.path.join(repo_root,'data/model_package/geofence_release.json')

else:

    model_category_list_file = r'c:\git\agentmorrisprivate\speciesnet-release-prep\labels_4.1.0_20261201_normalized.txt'
    taxonomy_file = r'G:\temp\rc_20261122\updates\taxonomy_4.1.0_20261201.txt'
    geofence_output_file = r'G:\temp\rc_20261122\updates\geofence_4.1.0_20261201.json'

rebuild_taxonomy = True

for geofence_base_file in geofence_base_files:
    assert os.path.isfile(geofence_base_file)

geofence_base_file_string = ','.join(['"' + s.replace('\\','/') + '"' for s in geofence_base_files])

assert os.path.isfile(geofence_fixes_file)
assert os.path.isfile(model_category_list_file)

cmd = 'python -m speciesnet.scripts.build_geofence_release'
cmd += f' --base {geofence_base_file_string} --fixes "{geofence_fixes_file}"'
cmd += f' --output "{geofence_output_file}" --labels_file "{model_category_list_file}"'
cmd += f' --taxonomy_file "{taxonomy_file}"'

if rebuild_taxonomy:
    cmd += ' --rebuild_taxonomy_list'
else:
    assert os.path.isfile(taxonomy_file)

cmd = cmd.replace('\\','/')
print(cmd); import clipboard; clipboard.copy(cmd)


#%% Validate taxonomy file

taxonomy_file = r'G:\temp\rc_20261122\updates\taxonomy_4.1.0_20261201.txt'

with open(taxonomy_file,'r') as f:
    lines = f.readlines()
    lines = [s.strip() for s in lines if len(s.strip()) > 0]

print('Read {} taxonomy lines'.format(len(lines)))

for s in lines:
    tokens = s.split(';')
    assert len(tokens) == 7

    # Everything should have a common name in the release taxonomy
    assert len(tokens[-1]) > 0


#%% Bulk geofence lookups

if True:

    # Make sure some Guatemalan species are allowed in Guatemala
    all_species = [
        'didelphis marsupialis',
        'didelphis virginiana',
        'dasypus novemcinctus',
        'urocyon cinereoargenteus',
        'nasua narica',
        'eira barbara',
        'conepatus semistriatus',
        'leopardus wiedii',
        'leopardus pardalis',
        'puma concolor',
        'panthera onca',
        'tapirus bairdii',
        'pecari tajacu',
        'tayassu pecari',
        'mazama temama',
        'mazama pandora',
        'odocoileus virginianus',
        'dasyprocta punctata',
        'tinamus major',
        'crax rubra',
        'meleagris ocellata',
        'gulo gulo' # Consistency check; this species should be blocked
        ]

    country ='guatemala'
    state = None

if False:

    # Make sure some PNW species are allowed in the right states
    all_species = \
        ['Taxidea taxus',
        'Martes americana',
        'Ovis canadensis',
        'Ursus americanus',
        'Lynx rufus',
        'Lynx canadensis',
        'Puma concolor',
        'Canis latrans',
        'Cervus canadensis',
        'Canis lupus',
        'Ursus arctos',
        'Marmota caligata',
        'Alces alces',
        'Oreamnos americanus',
        'Odocoileus hemionus',
        'Vulpes vulpes',
        'Lepus americanus',
        'Mephitis mephitis',
        'Odocoileus virginianus',
        'Marmota flaviventris',
        'tapirus bairdii' # Consistency check; this species should be blocked
        ]

    all_species = [s.lower() for s in all_species]

    country = 'USA'
    state = 'WA'
    # state = 'MT'

if False:

    all_species = ['ammospermophilus harrisii']
    country = 'USA'
    state = 'CA'

for species in all_species:

    taxonomy_info = taxonomy_handler.binomial_name_to_taxonomy_info[species]
    allowed = taxonomy_handler.species_allowed_in_country(
        species, country, state=state, return_status=True)
    state_string = ''
    if state is not None:
        state_string = ' ({})'.format(state)
    print('{} ({}) for {}{}: {}'.format(taxonomy_info['common_name'],species,country,state_string,allowed))


#%% Compare the SpeciesNet release taxonomy file to the .json WI taxonomy file

"""
At some point I grabbed the WI taxonomy and stored in a .json file mapping five-
to seven-token IDs.  wi_taxonomy_utils took a dependency on that file, and before
porting wi_taxonomy_utils over to the SpeciesNet release taxonomy, I want to double-check
that they exist in the same universe.

tl;dr: they are in the same universe.  Differences are just changes to GUIDs or common names.
"""

import os
import json

from tqdm import tqdm

speciesnet_model_folder = os.path.expanduser('~/models/speciesnet/crop')
release_taxonomy_file = os.path.join(speciesnet_model_folder,'taxonomy_release.txt')

with open(release_taxonomy_file,'r') as f:
    release_taxonomy_lines = f.readlines()
release_taxonomy_lines = [s.strip() for s in release_taxonomy_lines]

print('Read {} lines from release taxonomy file'.format(len(release_taxonomy_lines)))

json_taxonomy_file = os.path.join(speciesnet_model_folder,'..','taxonomy_mapping.json')

with open(json_taxonomy_file,'r') as f:
    json_taxonomy = json.load(f)

print('Read {} lines from json taxonomy file'.format(len(json_taxonomy)))

all_seven_token_ids = set()

for five_token_id in json_taxonomy.keys():
    assert len(five_token_id.split(';')) == 5
    seven_token_id = json_taxonomy[five_token_id]
    assert len(seven_token_id.split(';')) == 7
    assert five_token_id in seven_token_id
    all_seven_token_ids.add(seven_token_id
                            )
# release_taxonomy_line = release_taxonomy_lines[0]

speciesnet_taxa_not_in_wi_taxonomy_as_seven_token_ids = []
speciesnet_taxa_not_in_wi_taxonomy_as_five_token_ids = []

for release_taxonomy_line in release_taxonomy_lines:
    tokens = release_taxonomy_line.split(';')
    assert len(tokens) == 7
    five_token_id = ';'.join(tokens[1:-1])
    if release_taxonomy_line not in all_seven_token_ids:
        speciesnet_taxa_not_in_wi_taxonomy_as_seven_token_ids.append(release_taxonomy_line)
    if five_token_id not in json_taxonomy:
        speciesnet_taxa_not_in_wi_taxonomy_as_five_token_ids.append(release_taxonomy_line)

print('{} of {} SpeciesNet taxa don\'t match the WI taxonomy file exactly:'.format(
    len(speciesnet_taxa_not_in_wi_taxonomy_as_seven_token_ids),len(release_taxonomy_lines)))

for s in speciesnet_taxa_not_in_wi_taxonomy_as_seven_token_ids:
    print(s)

print('\n{} of {} SpeciesNet taxa don\'t match the WI taxonomy file even as five-token IDs:'.format(
    len(speciesnet_taxa_not_in_wi_taxonomy_as_five_token_ids),len(release_taxonomy_lines)))

for s in speciesnet_taxa_not_in_wi_taxonomy_as_five_token_ids:
    print(s)


#%% Taxonomy mapping (init)

import os
from megadetector.utils.path_utils import insert_before_extension

# A .csv file with columns:
#
# latin,common,original_latin,original_common
#
# Typically latin and common are empty when we start
# this process.  Often one of the other columns is empty as well.
# input_fn = 'c:/git/agentmorrisprivate/taxonomy-lists/seattleish-camera-traps_speciesnet.csv'
# input_fn = 'c:/git/agentmorrisprivate/taxonomy-lists/snapshot_serengeti_input.csv'
input_fn = 'c:/git/agentmorrisprivate/taxonomy-lists/fstop_input.csv'
output_fn = insert_before_extension(input_fn,'speciesnet',separator='_')
assert os.path.isfile(input_fn)

required_columns = ('latin','common','original_latin','original_common')


#%% Taxonomy mapping (iterative lookup)

assert taxonomy_handler is not None

import pandas as pd
from megadetector.utils.ct_utils import is_empty

df = pd.read_csv(input_fn)

input_length = len(df)

# Remove rows where is_empty(x) is true for every column in the row
df = df[~df.apply(lambda row: all(is_empty(val) for val in row), axis=1)]

n_empty = input_length - len(df)
print('Removed {} empty rows (of {})'.format(n_empty,input_length))

for s in required_columns:
    assert s in df.columns

failed_matches = []

# i_row = 0; row = df.iloc[i_row]
for i_row,row in df.iterrows():

    if ((not is_empty(row['latin'])) or (not is_empty(row['common']))):
        assert ((not is_empty(row['latin'])) and (not is_empty(row['common']))), \
            'If one of the SpeciesNet names is populated, both should be'

    if not is_empty(row['latin']):
        taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(row['latin'])
        assert taxonomy_info['binomial_name'] == row['latin']
        assert taxonomy_info['common_name'] == row['common']
        continue

    if not is_empty(row['common']):
        taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(row['common'])
        assert taxonomy_info['binomial_name'] == row['latin']
        assert taxonomy_info['common_name'] == row['common']
        continue

    if not is_empty(row['original_latin']):

        latin_match = False

        try:
            taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(row['original_latin'])
            latin_match = True
        except Exception:
            pass

        if latin_match:
            latin = taxonomy_info['binomial_name']
            common = taxonomy_info['common_name']
            print('Mapped {} ({}) to {} ({})'.format(
                row['original_latin'],row['original_common'],
                latin,common))
            df.loc[i_row, 'latin'] = latin
            df.loc[i_row, 'common'] = common
            continue

    if not is_empty(row['original_common']):

        common_match = False

        try:
            taxonomy_info = taxonomy_handler.species_string_to_taxonomy_info(row['original_common'])
            common_match = True
        except Exception:
            pass

        if common_match:
            latin = taxonomy_info['binomial_name']
            common = taxonomy_info['common_name']
            print('Mapped {} ({}) to {} ({})'.format(
                row['original_latin'],row['original_common'],
                latin,common))
            df.loc[i_row, 'latin'] = latin
            df.loc[i_row, 'common'] = common
            continue

    failed_matches.append((row['original_latin'],row['original_common']))

# ...for each row

for failed_match in failed_matches:
    print('No match for {} ({})'.format(
        failed_match[0],failed_match[1]))

df.to_csv(output_fn,index=False)


#%% Find non-species geofencing rules

import json

geofencing_file = os.path.join(model_base,'crop','geofence_release.2025.02.27.0702.json')

non_species_rules = set()

# geofence_base.json only contains species-level results
# geofencing_file = 'c:/git/cameratrapai/data/geofence_base.json'

with open(geofencing_file,'r') as f:
    geofence_dict = json.load(f)

for taxon in geofence_dict.keys():
    tokens = taxon.split(';')
    assert len(tokens) == 5
    for token in tokens:
        if len(token) == 0:
            non_species_rules.add(taxon)
            break

print('Found {} non-species-level rules (of {})'.format(
    len(non_species_rules),len(geofence_dict)))


#%% Check whether a species should get geofenced...

# ...according to the speciesnet package

import json

from speciesnet.geofence_utils import should_geofence_animal_classification
from speciesnet.geofence_utils import geofence_animal_classification
from speciesnet.ensemble import _load_taxonomy_from_file

country = 'COL'
state = None # 'CA'
# taxon_name = 'neotamias species'
# taxon_name = 'eastern grey kangaroo'
taxon_name = 'hippopotamus'

taxonomy_map = _load_taxonomy_from_file(taxonomy_file)
species_string = taxonomy_handler.species_string_to_canonical_species_string(taxon_name)
taxonomy_info = taxonomy_handler.taxonomy_string_to_taxonomy_info[species_string]

# Generate a seven-token string
taxonomy_string_long = taxonomy_info_to_taxonomy_string(taxonomy_info=taxonomy_info,
                                                        include_taxon_id_and_common_name=True)

with open(geofencing_file,'r') as f:
    geofence_map = json.load(f)

should_gefence = should_geofence_animal_classification(
                    label=taxonomy_string_long,
                    country=country,
                    admin1_region=state,
                    geofence_map=geofence_map,
                    enable_geofence=True)

print('Should geofence {} ({},{}): {}'.format(taxon_name,country,state,should_gefence))

label,score,prediction_source = geofence_animal_classification(
                                    labels=[taxonomy_string_long],
                                    scores=[1.0],
                                    country=country,
                                    admin1_region=state,
                                    taxonomy_map=taxonomy_map,
                                    geofence_map=geofence_map,
                                    enable_geofence=True)
