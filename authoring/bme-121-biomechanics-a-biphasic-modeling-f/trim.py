from pathlib import Path
import sys,re
root=Path('upstream-repo/src')
dest=Path(sys.argv[1])/'environment/src'
files=['base/Gauss.hpp','base/shapeFunction.hpp','Fluid/FluidModel.hpp','Fluid/PermeabilityBase.hpp','Fluid/PermeabilityModels.hpp','SolidSkeleton/SolidSkeletonModel.hpp','SolidSkeleton/ConstitutiveModelBase.hpp','SolidSkeleton/models/constitutive/DecomposedModel.hpp','SolidSkeleton/models/components/IsochoricModels.hpp','SolidSkeleton/models/components/VolumetricModels.hpp','System/Artery.hpp','System/ArteryState.hpp','System/ArteryProfileCache.hpp','System/StateVector.cpp','System/StateVector.hpp','System/GlobalResidualAssembler.hpp','System/DofLayout.hpp','NewtonSolver/NewtonSolver.hpp','NewtonSolver/NewtonSolver.cpp']
for f in files:
    s=(root/f).read_text()
    def cut(a,b):
        global s
        start=s.index(a)
        s=s[:start]+s[s.index(b,start):]
    s=re.sub(r'#include <autodiff/.*\n','',s)
    if f.startswith('base/'):
        s=s.replace('#include "base/Logger.hpp"','#include <iostream>')
        s=re.sub(r'make_console_logger.*?error\((.*)\);',r'std::cerr << \1;',s)
    if f.endswith(('FluidModel.hpp','SolidSkeletonModel.hpp')):
        cut('// Autodiff','};')
        if 'Solid' in f:cut('// Include','#include "models/constitutive/Decomposed')
    if f.endswith('Base.hpp'):cut('// Autodiff','// Template implementation')
    if f.endswith('PermeabilityModels.hpp'):
        cut('/**','class StrainDependent')
        cut('// Example','#endif')
    if f.endswith('IsochoricModels.hpp'):cut('/**\n * @brief Ogden','class FungIsochoricModel')
    if f.endswith('VolumetricModels.hpp'):cut('/**\n * @brief Base class template for porous','class HybridRevised')
    if f.endswith('GlobalResidualAssembler.hpp'):
        s=re.sub(r'\s*if constexpr \(std::is_same_v<Scalar, double>\) \{\n(.*?)\n +\} else \{.*?\n +\}',lambda m:'\n'+m[1][2:],s,flags=re.S)
    if 'NewtonSolver' in f:
        s=re.sub(r'.*(?:Logger|logger_|autodiff_jacobian_|AutodiffJacobian|Eigen/Sparse|NewtonResult).*\n','',s)
        s=s.replace('FluidModel& fluid_model,','FluidModel& fluid_model)').replace('state_vector_(DofLayout::from_num_dofs(numOfDOF)),','state_vector_(DofLayout::from_num_dofs(numOfDOF)) {}')
        if f.endswith('.hpp'):
            cut('\tbool converged','class Solver')
            cut('void NewtonMethodIncremental','bool NewtonMethod(')
            cut('Eigen::VectorXd assemble_RHS','};')
            s=s.replace("FluidModel& fluid_model)", "FluidModel& fluid_model);").replace('\t};','};')
        else:
            cut('void Solver::NewtonMethodIncremental','bool Solver::NewtonMethod(')
            s=s[:s.index('const double relaxation) {')]+'''const double relaxation) {
  // Restore the coupled solve at artery.DeltaP(). Commit the state on success.
  return false;
}
'''
    s=re.sub(r'[ \t]+\n','\n',s)
    s=re.sub(r'\n{3,}','\n\n',s)
    out=dest/f
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(s)
