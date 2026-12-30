"""

test_find_undocumented_class_parameters.py

Tests the script that finds class parameters that are missing from our documentation.  This
doesn't run the script on the repo, that's a manual step.

"""

#%% Imports

import os

from megadetector.utils.find_undocumented_class_parameters import \
    find_undocumented_class_parameters, get_documented_module_files


#%% Constants

test_source = """
class Options:

    #: Class variables aren't checked
    a_class_variable = 0

    def __init__(self, x):

        #: Documented
        self.documented = None

        self.documented_at_end_of_line = [1,
            2] #: Also documented

        # Regular comment
        self.regular_comment = None

        self.no_comment: int = 0

        #: Not directly above the assignment
        if x:
            self.comment_above_if = 1
        else:
            self.comment_above_if = 2

        if x:
            self.documented_later = 1
        #: Documented, but not where it's first assigned
        self.documented_later = 2

        #: Left out on purpose
        #:
        #: :meta private:
        self.meta_private = None

        self._private = None
        self.first, self.second = x
        self.documented.some_field = 1
        local_variable = 1

    def another_function(self):
        self.not_in_constructor = 1

class _PrivateClass:
    def __init__(self):
        self.x = 1

def some_function():
    class LocalClass:
        def __init__(self):
            self.x = 1
"""


#%% Tests

def test_find_undocumented_class_parameters():
    """
    Checks which parameters are reported, and the line numbers they're reported with.
    """

    results = find_undocumented_class_parameters(test_source)

    assert [r[2] for r in results] == \
        ['regular_comment','no_comment','comment_above_if','first','second']
    assert all(r[1] == 'Options' for r in results)

    lines = test_source.split('\n')
    for line_number,_,parameter_name in results:
        assert 'self.' + parameter_name in lines[line_number-1]


def test_get_documented_module_files():
    """
    Checks that modules are found via the .rst files in the docs folder.
    """

    module_files = [os.path.basename(fn) for fn in get_documented_module_files()]
    assert 'run_detector_batch.py' in module_files
    assert 'test_find_undocumented_class_parameters.py' not in module_files
