from Cython.Build import cythonize
from setuptools import Extension, setup
import numpy as np

extensions = [Extension('arraycore.' + mod, ['arraycore/' + mod + '.pyx'],
                        include_dirs=[np.get_include()])
              for mod in ('preprocessing', 'alignment', 'detection')]
setup(ext_modules=cythonize(extensions, language_level=3))
