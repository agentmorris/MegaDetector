"""

find_undocumented_class_parameters.py

Finds class parameters that are missing from our documentation.

We document class parameters by putting a comment that starts with "#:" (rather than "#")
directly above the line in the constructor where the parameter is first assigned, like this:

    #: Folder where images live
    self.image_folder = None

Sphinx silently leaves out parameters without a comment like this, so it's easy not to notice
when one is missing, or when there's something between the comment and the assignment.

By default, checks every module that is included in our documentation (i.e., that is listed in
one of the .rst files in docs/source).  To leave a parameter out of the documentation on
purpose, add ":meta private:" to its comment, or start its name with an underscore:

    #: Have we already printed a warning about this?
    #:
    #: :meta private:
    self.printed_warning = False

This script is run manually, from anywhere in a clone of the repo:

python -m megadetector.utils.find_undocumented_class_parameters

"""

#%% Imports and constants

import argparse
import ast
import os
import re
import sys

repo_base = os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..'))


#%% Support functions

def _get_self_attribute_name(node):
    """
    Returns the name of the attribute if [node] is an expression like "self.x", otherwise None.
    """

    if isinstance(node,ast.Attribute) and isinstance(node.value,ast.Name) and \
       (node.value.id == 'self'):
        return node.attr
    return None


def _has_documentation_comment(assignment, lines):
    """
    Determines whether Sphinx will find a "#:" comment for an assignment, i.e. whether there is
    one directly above it, or at the end of its last line.

    Args:
        assignment (ast.stmt): the assignment
        lines (list): the lines of the file that [assignment] comes from

    Returns:
        bool: whether [assignment] has a "#:" comment
    """

    # Line numbers in [assignment] start at 1
    if (assignment.lineno > 1) and lines[assignment.lineno-2].strip().startswith('#:'):
        return True

    # Column offsets are in bytes
    last_line = lines[assignment.end_lineno-1].encode('utf-8')
    return last_line[assignment.end_col_offset:].strip().startswith(b'#:')


#%% Main functions

def find_undocumented_class_parameters(source):
    """
    Finds parameters that are assigned in class constructors without a "#:" comment.  Ignores
    names that start with an underscore, and classes defined within functions, neither of which
    are included in the documentation.

    Args:
        source (str): the contents of a Python file

    Returns:
        list: a list of (line number, class name, parameter name) tuples, in the order in which
        they appear in the file.  The line number is where the parameter is first assigned.
    """

    lines = source.split('\n')
    undocumented_parameters = []

    for class_node in ast.parse(source).body:

        if (not isinstance(class_node,ast.ClassDef)) or class_node.name.startswith('_'):
            continue

        for constructor in class_node.body:

            if (not isinstance(constructor,ast.FunctionDef)) or (constructor.name != '__init__'):
                continue

            # Maps parameter names to the line where each is first assigned
            parameter_to_line = {}
            documented_parameters = set()

            for node in ast.walk(constructor):

                if isinstance(node,ast.Assign):
                    targets = node.targets
                elif isinstance(node,ast.AnnAssign):
                    targets = [node.target]
                else:
                    continue

                for target in targets:

                    # Handle assignments like "self.a, self.b = 1, 2"
                    elements = target.elts if isinstance(target,(ast.Tuple,ast.List)) else [target]

                    for element in elements:

                        name = _get_self_attribute_name(element)
                        if (name is None) or name.startswith('_'):
                            continue

                        # ast.walk() doesn't visit nodes in the order in which they appear
                        parameter_to_line[name] = min(node.lineno,
                                                      parameter_to_line.get(name,node.lineno))
                        if _has_documentation_comment(node,lines):
                            documented_parameters.add(name)

                    # ...for each element

                # ...for each target

            # ...for each node in the constructor

            for name in parameter_to_line:
                if name not in documented_parameters:
                    undocumented_parameters.append((parameter_to_line[name],class_node.name,name))

        # ...for each function in this class

    # ...for each class

    return sorted(undocumented_parameters)

# ...def find_undocumented_class_parameters(...)


def get_documented_module_files():
    """
    Finds the Python files for all the modules that are included in our documentation.

    Returns:
        list: sorted list of absolute paths
    """

    docs_folder = os.path.join(repo_base,'docs','source')
    assert os.path.isdir(docs_folder), \
        'Could not find {}, this script has to be run in a clone of the repo'.format(docs_folder)

    module_files = set()

    for fn in os.listdir(docs_folder):

        if not fn.endswith('.rst'):
            continue

        with open(os.path.join(docs_folder,fn),'r',encoding='utf-8') as f:
            module_names = re.findall(r'^\.\. automodule:: (\S+)',f.read(),flags=re.MULTILINE)

        for module_name in module_names:
            module_base = os.path.join(repo_base,*module_name.split('.'))
            module_file = module_base + '.py'
            if not os.path.isfile(module_file):
                module_file = os.path.join(module_base,'__init__.py')
            assert os.path.isfile(module_file), \
                'Could not find module {}, listed in {}'.format(module_name,fn)
            module_files.add(module_file)

    # ...for each .rst file

    return sorted(module_files)

# ...def get_documented_module_files(...)


#%% Command-line driver

def main(): # noqa

    parser = argparse.ArgumentParser(
        description='Find class parameters that are missing from the documentation')
    parser.add_argument(
        'files',
        type=str,
        nargs='*',
        help='Python files to check (defaults to all modules that are included in the documentation)')
    args = parser.parse_args()

    files = args.files if len(args.files) > 0 else get_documented_module_files()
    n_undocumented_parameters = 0

    for fn in files:
        with open(fn,'r',encoding='utf-8') as f:
            undocumented_parameters = find_undocumented_class_parameters(f.read())
        for line_number,class_name,parameter_name in undocumented_parameters:
            print('{}:{}: {}.{}'.format(os.path.relpath(fn),line_number,class_name,parameter_name))
        n_undocumented_parameters += len(undocumented_parameters)

    print('Checked {} files, found {} undocumented class parameters'.format(
        len(files),n_undocumented_parameters))

    if n_undocumented_parameters > 0:
        sys.exit(1)

if __name__ == '__main__':
    main()
