# 该块儿仅为框架，不可直接拿走使用
# 此代码为Qtdesigner生成的ui转py文件
# 源码未动，效果图如下
class Ui_Form(object):
    def setupUi(self, Form):
        Form.setObjectName("Form")
        Form.resize(1043, 453)
        Form.setAcceptDrops(True)
        self.lineEdit = QtWidgets.QLineEdit(Form)
        self.lineEdit.setGeometry(QtCore.QRect(70, 230, 881, 41))
        self.lineEdit.setAcceptDrops(True)
        self.lineEdit.setStyleSheet("font: 12pt \"Arial\";")
        self.lineEdit.setText("")
        self.lineEdit.setObjectName("lineEdit")
        self.label = QtWidgets.QLabel(Form)
        self.label.setGeometry(QtCore.QRect(430, 160, 311, 41))
        self.label.setStyleSheet(
            "font: 12pt \"黑体\";\n"
            "font: 14pt \"微软雅黑\";"
                                )
        self.label.setObjectName("label")

        self.retranslateUi(Form)
        QtCore.QMetaObject.connectSlotsByName(Form)

    def retranslateUi(self, Form):
        _translate = QtCore.QCoreApplication.translate
        Form.setWindowTitle(_translate("Form", "Form"))
        self.label.setText(_translate("Form", "扫地僧-smile"))
