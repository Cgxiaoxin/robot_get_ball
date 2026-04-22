import numpy as np
from carm import carm_py


camera_to_robot = np.array([[ -0.9996063,  -0.01935055,   0.0203176,  443.80507159],
                    [ -0.02423086,  0.96044887, -0.27740013, 299.05093025],
                    [ -0.01414617, -0.27778323, -0.96053962, 734.35176795],
                    [  0.         ,  0.     ,      0.     ,      1.        ]], dtype=np.float64)

k = np.array([[386.76, 0.0, 328.32],
                  [0.0, 386.08, 240.87],
                  [0.0, 0.0, 1.0]], dtype=np.float64)

def pixel_to_camera(u, v, z, k):
    """
           输入像素坐标u， v和深度值z以及内参k
           :param u: 像素坐标u
           :param v: 像素坐标v
           :param z: 像素坐标z
           :param k: 相机内参
           :return: 相机坐标
           """
    cx = (u - k[0][2]) * z / k[0][0]
    cy = (v - k[1][2]) * z / k[1][1]
    cz = z

    return [cx, cy, cz]


def computer_worl(u, v, z):
    # 单位毫米
    # u, v, z = 220, 394, 513
    camera_pos = pixel_to_camera(u, v, z, k)
    # print(camera_pos)
    # if abs(abs(u) - abs(266)) > 30:
    #     camera_pos[0] = camera_pos[0] + abs(abs(u) - abs(266)) / 30 * 7 + 45
    print("camera_pos:", camera_pos)
    ori_camera_pos = np.array(camera_pos)
    ori_camera_pos = np.vstack((ori_camera_pos.reshape((3, 1)), np.array((1))))
    print(ori_camera_pos)

    world_pos = camera_to_robot @ ori_camera_pos
    world_pos[2] -= 0.037
    world_pos = world_pos.reshape(1,4)
    return world_pos[-1]


class RoboticArm:
    def __init__(self, ip):
        self.ip = ip
        self.orange = []
        self.blue = []
        self.red = []

    def connect(self):
        self.carm = carm_py.CArmSingleCol(self.ip)
        self.carm.set_ready()
        return self.carm

    def rm_get_current_arm_state(self):
        """
        获取机械臂当前姿态
        :return: 当前笛卡尔位子（m/rad)，关节弧度（rad)
        """
        current_pos = self.carm.get_cart_pose()
        current_joint = self.carm.get_joint_pos()
        return current_pos, current_joint

    def move_cart(self, x, y, z, is_sync=True):
        target_pos = [x, y, z, 0.6527460217475891, -0.2762809991836548, 0.6339629888534546, -0.30932700634002686]
        # ret = self.carm.get_cart_pose()
        ret = self.carm.move_line_pose(target_pos, is_sync)
        print("控制结果：", ret)
        return ret

    def get_ball(self,detected_balls, auto=False):
        for k in detected_balls:
            if k['color'] == 'orange':
                self.orange.append(k['coordinates'])
            elif k['color'] == 'blue':
                self.blue.append(k['coordinates'])
            elif k['color'] == 'red':
                self.red.append(k['coordinates'])
        get_pos = []
        if not auto:
            if self.orange:
                for i in self.orange:
                    world_pos = computer_worl(i[0], i[1], i[2] * 1000)
                    get_pos.append(world_pos)
            if self.blue:
                for j in self.blue:
                    world_pos = computer_worl(j[0], j[1], j[2] * 1000)
                    get_pos.append(world_pos)
            if self.red:
                for l in self.red:
                    world_pos = computer_worl(l[0], l[1], l[2] * 1000)
                    get_pos.append(world_pos)
        else:
            pass

        return get_pos

if "__main__" == __name__:
    robot = RoboticArm("10.42.0.101")
    robot.connect()
    robot.move_cart(0.623, 0.0018, 0.113)
# x +55 +62
