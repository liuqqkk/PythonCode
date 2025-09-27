import tkinter as tk

# 创建应用程序窗口页面
root = tk.Tk()
root.geometry('500x300+100+100')
root.title('界面')

# 创建框架
frame1 = tk.Frame(root)
frame1.pack()

img = tk.PhotoImage(file='D:\pythonProject\yemian\gdou1.gif ')
label_img = tk.Label(frame1, image=img, padx=30, pady=30, bd=30)
label_img.pack(side=tk.TOP)

tk.Label(frame1, text='指导老师：徐华兵\n作者：海信1211\n海信1211', height=25, font=30, padx=25, pady=20, anchor=tk.S).pack(side=tk.BOTTOM, anchor= tk.CENTER)

#zhuanhuan_img = tk.PhotoImage(file='D:\pythonProject\yemian\zhuanhuan.png ')

#zhuanhuan_btn =tk.Button(frame1, image=zhuanhuan_img, bd=0 )

#zhuanhuan_btn.place(relx=0.9, rely=0.8, anchor=tk.CENTER )

#frame2 = tk.Frame(root)
#frame2.pack()

#def sure():
    #frame1.pack_forget()
    #frame2.pack()

#zhuanhuan_btn.config(command=sure)

# 启动消息循环
root.mainloop()