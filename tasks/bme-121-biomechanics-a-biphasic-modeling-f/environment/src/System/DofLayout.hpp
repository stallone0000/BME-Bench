#ifndef SOLVER_DOF_LAYOUT_HPP
#define SOLVER_DOF_LAYOUT_HPP

struct DofLayout {
  int num_dofs = 0;
  int num_nodes = 0;
  int first_node = 0;
  int last_node = 0;
  int flow_rate = 0;
  int a = 0;
  int b = 0;

  static DofLayout from_num_dofs(int num_dofs_in) {
    DofLayout layout;
    layout.num_dofs = num_dofs_in;
    layout.num_nodes = num_dofs_in - 3;
    layout.first_node = 0;
    layout.last_node = layout.num_nodes - 1;
    layout.flow_rate = layout.num_nodes;
    layout.a = layout.num_nodes + 1;
    layout.b = layout.num_nodes + 2;
    return layout;
  }
};

#endif
