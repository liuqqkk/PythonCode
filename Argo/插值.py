import tkinter as tk
from tkinter import messagebox
from scipy import interpolate

# 主窗口
root = tk.Tk()
root.title("插值计算器")
root.geometry("400x300")

# 标签和输入框
tk.Label(root, text="深度1:").grid(row=0, column=0)
depth1_entry = tk.Entry(root)
depth1_entry.grid(row=0, column=1)

tk.Label(root, text="溶解氧值1:").grid(row=1, column=0)
oxygen1_entry = tk.Entry(root)
oxygen1_entry.grid(row=1, column=1)

tk.Label(root, text="深度2:").grid(row=2, column=0)
depth2_entry = tk.Entry(root)
depth2_entry.grid(row=2, column=1)

tk.Label(root, text="溶解氧值2:").grid(row=3, column=0)
oxygen2_entry = tk.Entry(root)
oxygen2_entry.grid(row=3, column=1)

tk.Label(root, text="插值溶解氧值:").grid(row=4, column=0)
interp_oxygen_entry = tk.Entry(root)
interp_oxygen_entry.grid(row=4, column=1)

result_label = tk.Label(root, text="对应深度: ")
result_label.grid(row=5, column=0, columnspan=2)


# 插值函数
def interpolate_depth():
    try:
        depth1 = float(depth1_entry.get())
        oxygen1 = float(oxygen1_entry.get())
        depth2 = float(depth2_entry.get())
        oxygen2 = float(oxygen2_entry.get())
        interp_oxygen = float(interp_oxygen_entry.get())

        x = [oxygen1, oxygen2]
        y = [depth1, depth2]

        f = interpolate.interp1d(x, y, kind='linear', fill_value="extrapolate")
        interp_depth = f(interp_oxygen)

        result_label.config(text=f"对应深度: {interp_depth:.2f}")
    except ValueError:
        messagebox.showerror("输入错误", "请输入有效的数值")


# 计算按钮
calc_button = tk.Button(root, text="计算", command=interpolate_depth)
calc_button.grid(row=6, column=0, columnspan=2)

# 运行主循环
root.mainloop()
