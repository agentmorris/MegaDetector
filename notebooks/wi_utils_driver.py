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


#%% Look up taxonomy info for a common name

common_name = 'sika deer'
info = taxonomy_handler.common_name_to_taxonomy_info[common_name]
s = taxonomy_info_to_taxonomy_string(info,include_taxon_id_and_common_name=True)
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


#%% Check whether a species should get geofenced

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
