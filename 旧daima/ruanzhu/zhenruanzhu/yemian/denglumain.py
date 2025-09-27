if __name__ == '__main__':
    app = QApplication(sys.argv)
    dialog = logindialog()
    if dialog.exec_() == QDialog.Accepted:
        demo = Demo()
        demo.show()
        sys.exit(app.exec_())
