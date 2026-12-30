set -eu
# Single kinetic phenotype per gate. All instrument degrees of freedom remain.
sed 's/self.center = np.zeros/self.basis[:,1:] = 0.\n        self.center = np.zeros/;s/modes = basis\[:,1:4\]/modes = np.cos(np.pi*(np.arange(len(basis))[:,None]+.5)\/len(basis)*np.arange(1,4))/' /solution/fit.py > panel/ot.py
