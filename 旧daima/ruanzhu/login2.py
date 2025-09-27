import tkinter as tk

# 创建应用程序窗口页面
root = tk.Tk()
root.geometry('400x300+100+100')
root.title('界面')

# 创建第一个框架
frame1 = tk.Frame(root)
frame1.pack()

img = tk.PhotoImage(file='D:\pythonProject\yemian\Gdou1.gif   ')
label_img = tk.Label(frame1, image=img, padx=30, pady=30, bd=30)
label_img.pack(side=tk.TOP)

tk.Label(frame1, text='指导老师：徐华兵\n作者：海信1211...', height=25, font=24, padx=30, pady=30, anchor=tk.S).pack(side=tk.BOTTOM, anchor= tk.CENTER)

# 启动消息循环
root.mainloop()