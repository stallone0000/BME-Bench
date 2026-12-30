#pragma once

struct Element
{
    int nodeIDs[4];
};

struct Mesh
{
    double* nodesX;
    double* nodesY;
    double* nodesZ;
    Element* elements;
    int nNodes;
    int nElements;
};

struct Constraint
{
    int node;
    int DOF;
    double value;
};

struct Pt3D
{
    double x;
    double y;
    double z;
    double w;
};
