from setuptools import find_packages, setup

package_name = 'stabilizer_pkg'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']), # 이 부분이 핵심입니다!
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='stabil',
    maintainer_email='stabil@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # 여기가 실행 명령어 설정입니다
            's100d_stabilizer = stabilizer_pkg.s100d_node:main',
        ],
    },
)