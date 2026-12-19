"""Original semantic category identification and switch calculation."""
import re
import numpy as np

def get_root_category(aoi):
    categories = {'function declaration', 'parameter', 'exception handling','variable declaration','loop', 'variable',
                                                    'conditional statement', 'external class','function call', 'argument', 'return','conditional block',
                                                        'comment', 'operator', 'externally defined variable or function', 'literal', 'assignment', 'operation'}
    # If AOI is an empty string, return None
    if aoi == '':
        return None

    # Remove suffixes like .1, .2, etc.
    root_category = re.sub(r'\.\d+$', '', aoi)

    # Check if the root category is in the allowed categories
    if root_category in categories:
        return root_category
    else:
        return None


SEMANTIC_CATEGORIES = (
    'function declaration',
    'parameter',
    'exception handling',
    'variable declaration',
    'loop',
    'variable',
    'conditional statement',
    'external class',
    'function call',
    'argument',
    'return',
    'conditional block',
    'comment',
    'operator',
    'externally defined variable or function',
    'literal',
    'assignment',
    'operation',
)


def calculate_semantic_category_switches(current_file, category_map):
    if 'geometry' not in current_file.columns or 'code' not in current_file.columns:
        raise ValueError("Gaze file must contain 'geometry' and 'code' columns.")

    geometry_index = current_file.columns.get_loc('geometry')
    code_index = current_file.columns.get_loc('code')
    aois = current_file.iloc[:, geometry_index + 1:code_index]
    switches = {category: 0 for category in SEMANTIC_CATEGORIES}
    previous_category = None
    recognized_aois = 0

    for _, row in aois.iterrows():
        active_indices = np.flatnonzero(row.to_numpy() == 1)
        if len(active_indices) == 0:
            continue

        aoi = aois.columns[active_indices[0]]
        current_category = get_root_category(aoi)
        if current_category is None and category_map is not None:
            mapped_categories = category_map.get(aoi)
            if mapped_categories:
                current_category = get_root_category(mapped_categories[0])

        if current_category is not None:
            recognized_aois += 1
            if previous_category is not None and previous_category != current_category:
                switches[previous_category] += 1
        previous_category = current_category

    return switches, recognized_aois


def calculate_switches(currentFile, aoiType):
    if aoiType == 'Tokens': #for smaller aoi (method tokens)
        aois = currentFile.iloc[:, 16:-2]
    else: 
        aois = currentFile.iloc[:, -2:] #for larger aoi (code v. participant summary)
    switches = 0  # counter variable
    curr_aoi = ''
    prev_aoi = ''
    
    for i, row in aois.iterrows():
        index = np.where(row == 1)
        curr_aoi = aois.columns[index]
        if len(curr_aoi) == 0:
            continue
        else:
            curr_aoi = curr_aoi[0]

        if curr_aoi != prev_aoi and type(curr_aoi) != float and type(prev_aoi) != float:
            switches  += 1
            prev_aoi = curr_aoi
    return switches

