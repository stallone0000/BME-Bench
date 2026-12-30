#pragma once
#include <string>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include "Common.h"

using namespace std;
class FEM3DD
{

public:

protected:

    double                       m_poissonRatio;

    int                         m_forceCount;
    int                         m_nDisplacementConstraints;
    int                         m_nTractionConstraints;
    int                         m_elementCount;
    int                         m_nodesCount;
    int                         m_boundaryElementCount;
    int                         m_nDims;
    bool                        m_bTetrahedron;
    bool                        m_bPiecewiseModulus;
    bool                        m_bLinearElasticMaterial;

    double* m_nodesX;
    double* m_nodesY;
    double* m_nodesZ;

    double m_modulus;

    Element* m_elements;
    Element* m_boundaryElements;
    Constraint* m_displacementConstraints;
    Constraint* m_tractionConstraints;

    std::vector<Eigen::Triplet<double> > m_triplets;

    void CalculateElementMatrix_Tetrahedron(Eigen::VectorXd &u, int whichElement);

    void LinearElastic(Eigen::MatrixXd& C_SE, double modulus);

public:
    FEM3DD();
    ~FEM3DD();

    void setup(double* nodesX, double* nodesY, double* nodesZ, Element* elements, int nNodes, int nElements,
        double modulus, double poissonRatio, bool bLinearElasticMaterial);

    void setup(Mesh &mesh, double modulus, double poissonRatio, bool bLinearElasticMaterial);

    void calculateStiffnessMatrix(Eigen::VectorXd& u, Eigen::SparseMatrix<double>& stiffnessMatrix);

    int GetNumberElements() { return m_elementCount; };
    int GetNumberNodes() { return m_nodesCount; };

    double* GetNodesX() { return m_nodesX; };
    double* GetNodesY() { return m_nodesY; };
    double* GetNodesZ() { return m_nodesZ; };
    Element* GetElements() { return m_elements; };

};

void compute_BN_matrix(Eigen::MatrixXd& B, Eigen::MatrixXd& F, Eigen::MatrixXd& BN);
