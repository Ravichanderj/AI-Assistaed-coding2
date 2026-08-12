'''student = {
    "Shankar":78,
    "sadhwil":534
    }
print(student['Shankar'])
print(student.keys())
print(student.values())
print(student.keys())
print(student.items())
student['Shankar'] = 456789
print(student)
student["Ramesh"]=3456789
print(student)
student.pop("sadhwil")
print(student)
del student["Shankar"]
print(student)
square = {x*x for x in range(5)}
print(square)
d = {}
for x in range(5):
    d[x] = x
    print(d)''' '''
letters = set(["shankar","kiran","fasak","chinni"])
print(letters)
A  = {'1','2','3'}
B = {'2','5','3'}
print(A|B)
print(A&B)
print(A^B)
print(A.symmetric_difference(B))''' '''
A = {1,2,3,4,}
A.add(5)
A.remove(2)
A.discard(3)
A.update({4,5,6})
print(A)''' '''
file = open("fasak","w")
file.write("Shankar\n")
file.write("Chinni\n")
file.write("Mg\n")
file.close()
file = open("fasak","r")
print(file.read())
file.close() '''
try:
    a = int(input("Enter number: "))
    b = int(input("Enter number: "))
    result = a / b

except ZeroDivisionError:
    print("Division by zero not allowed")
else:
    print("Result:", result)




































