import math, torch
def d_x_d_t(y, x, t, omega):
    alpha = 1 - (x**2 + y**2) ** 0.5
    f_x = alpha * x - omega * y
    return f_x

def d_y_d_t(y, x, t, omega):
    alpha = 1 - (x**2 + y**2) ** 0.5
    f_y = alpha * y + omega * x
    return f_y

def d_z_d_t(x, y, z, t, params, ode_params):
    """

    :param x:
    :param y:
    :param z:
    :param t:
    :param params:
    :param ode_params: Nx15
    :return:
    """
    A = ode_params.A
    f2 = ode_params.f2
    params=params.to(x.device)
    a_p, a_q, a_r, a_s, a_t = params[:, 0].view(-1, 1), params[:, 3].view(-1, 1), params[:, 6].view(-1, 1), params[:, 9].view(-1, 1), params[:, 12].view(-1, 1)

    b_p, b_q, b_r, b_s, b_t = params[:, 1].view(-1, 1), params[:, 4].view(-1, 1), params[:, 7].view(-1, 1), params[:, 10].view(-1, 1), params[:, 13].view(-1, 1)

    theta_p, theta_q, theta_r, theta_s, theta_t = params[:, 2].view(-1, 1), params[:, 5].view(-1, 1), params[:, 8].view(-1, 1), params[:, 11].view(-1, 1), params[:, 14].view(-1, 1)

    theta = torch.atan2(y, x).to(x.device)
    delta_theta_p = torch.fmod(theta - theta_p, 2 * math.pi)
    delta_theta_q = torch.fmod(theta - theta_q, 2 * math.pi)
    delta_theta_r = torch.fmod(theta - theta_r, 2 * math.pi)
    delta_theta_s = torch.fmod(theta - theta_s, 2 * math.pi)
    delta_theta_t = torch.fmod(theta - theta_t, 2 * math.pi)

    z_p = a_p * delta_theta_p * \
          torch.exp((- delta_theta_p * delta_theta_p / (2 * b_p * b_p)))

    z_q = a_q * delta_theta_q * \
          torch.exp((- delta_theta_q * delta_theta_q / (2 * b_q * b_q)))

    z_r = a_r * delta_theta_r * \
          torch.exp((- delta_theta_r * delta_theta_r / (2 * b_r * b_r)))

    z_s = a_s * delta_theta_s * \
          torch.exp((- delta_theta_s * delta_theta_s / (2 * b_s * b_s)))

    z_t = a_t * delta_theta_t * \
          torch.exp((- delta_theta_t * delta_theta_t / (2 * b_t * b_t)))

    z_0_t = (A * torch.sin(2 * math.pi * f2 * t))

    z_p = z_p.to(x.device)
    z_q = z_q.to(x.device)
    z_r = z_r.to(x.device)
    z_s = z_s.to(x.device)
    z_t = z_t.to(x.device)
    z_0_t = z_0_t.to(x.device)

    f_z = -1 * (z_p + z_q + z_r + z_s + z_t) - (z - z_0_t)
    return f_z
