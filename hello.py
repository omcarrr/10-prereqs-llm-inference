with open("fileWriteCheck/log.txt","w") as f:
    f.write("\nhi this is omkar,\ni m writing this inside this log file - day 1\n")


with open("fileWriteCheck/log.txt","r") as f:
    for line in f:
        print(line.strip())

with open("fileWriteCheck/log.txt","a") as f:
    f.write("\nhello this is - day 2")

    
with open("fileWriteCheck/log.txt","r") as f:
    for line in f:
        print(line.strip())
